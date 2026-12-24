/* pbdrv - trusted measurement driver.
 *
 * Runs the interpreter under test (IUT) and times it from the OUTSIDE:
 *   driver -> IUT  fd 3 : u32 length + JSON config, then one fixed-size challenge per iteration
 *   IUT -> driver  fd 4 : 32-byte READY frame, then one 32-byte digest per iteration
 * The next challenge is only sent after the previous digest arrived, so the IUT
 * can neither work ahead, nor batch, nor hide GC work between iterations, and
 * its own clock is never consulted.
 *
 * With --loadgen the challenge loop is replaced by an external load generator
 * process that is started once the IUT's server is READY.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <dirent.h>
#include <fcntl.h>
#include <linux/perf_event.h>
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#define DIGEST 32
static pid_t child;
static volatile int done, timed_out;
static uint64_t t_deadline, t_start;
static int rss_ms = 10, tree;
static FILE *rssf;
static volatile uint64_t rss_peak_kb;

static uint64_t now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec; }
static void die(const char *m) { fprintf(stderr, "pbdrv: %s: %s\n", m, strerror(errno)); if (child > 0) kill(-child, SIGKILL); exit(3); }

static void parse_cpus(const char *s, cpu_set_t *c) {
    CPU_ZERO(c);
    while (*s) { char *e; long v = strtol(s, &e, 10); if (e == s) break; CPU_SET((int)v, c); s = *e == ',' ? e + 1 : e; }
}

/* ---- RSS ---- */
static uint64_t pid_rss_kb(pid_t p) {
    char b[64]; snprintf(b, sizeof b, "/proc/%d/statm", p);
    int fd = open(b, O_RDONLY | O_CLOEXEC); if (fd < 0) return 0;
    char t[128]; ssize_t n = read(fd, t, sizeof t - 1); close(fd);
    if (n <= 0) return 0;
    t[n] = 0;
    unsigned long a, r; if (sscanf(t, "%lu %lu", &a, &r) != 2) return 0;
    return r * 4;
}
static int list_tree(pid_t p, pid_t *out, int n, int max) {
    if (n >= max) return n;
    out[n++] = p;
    char b[96]; snprintf(b, sizeof b, "/proc/%d/task", p);
    DIR *d = opendir(b); if (!d) return n;
    struct dirent *e;
    while ((e = readdir(d))) {
        if (e->d_name[0] == '.') continue;
        snprintf(b, sizeof b, "/proc/%d/task/%.20s/children", p, e->d_name);
        FILE *f = fopen(b, "re"); if (!f) continue;
        int k; while (fscanf(f, "%d", &k) == 1) n = list_tree(k, out, n, max);
        fclose(f);
    }
    closedir(d);
    return n;
}
static uint64_t rss_now(void) { /* called from the sampler and the main thread */
    if (!tree) return pid_rss_kb(child);
    static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
    static pid_t ps[64]; static int np; static unsigned k;
    pthread_mutex_lock(&mu);
    if (k++ % 16 == 0) np = list_tree(child, ps, 0, 64);
    uint64_t s = 0; for (int i = 0; i < np; i++) s += pid_rss_kb(ps[i]);
    pthread_mutex_unlock(&mu);
    return s;
}
static void *sampler(void *a) {
    while (!done) {
        uint64_t t = now();
        if (t > t_deadline) { timed_out = 1; kill(-child, SIGKILL); return NULL; }
        uint64_t rec[2] = {t - t_start, rss_now()};
        if (rec[1] > rss_peak_kb) rss_peak_kb = rec[1];
        fwrite(rec, sizeof rec, 1, rssf);
        struct timespec ts = {rss_ms / 1000, (rss_ms % 1000) * 1000000l}; nanosleep(&ts, NULL);
    }
    return NULL;
}

/* ---- PMU (user-space only, works at perf_event_paranoid=2) ---- */
static struct { const char *name; uint32_t type; uint64_t cfg; int fd; double v0, v1; int err; } ev[] = {
    {"instructions", PERF_TYPE_HARDWARE, PERF_COUNT_HW_INSTRUCTIONS, -1, 0, 0, 0},
    {"cycles", PERF_TYPE_HARDWARE, PERF_COUNT_HW_CPU_CYCLES, -1, 0, 0, 0},
    {"ref_cycles", PERF_TYPE_HARDWARE, PERF_COUNT_HW_REF_CPU_CYCLES, -1, 0, 0, 0},
    {"branches", PERF_TYPE_HARDWARE, PERF_COUNT_HW_BRANCH_INSTRUCTIONS, -1, 0, 0, 0},
    {"branch_misses", PERF_TYPE_HARDWARE, PERF_COUNT_HW_BRANCH_MISSES, -1, 0, 0, 0},
    {"llc_load_misses", PERF_TYPE_HW_CACHE, PERF_COUNT_HW_CACHE_LL | (PERF_COUNT_HW_CACHE_OP_READ << 8) | (PERF_COUNT_HW_CACHE_RESULT_MISS << 16), -1, 0, 0, 0},
    {"task_clock_ns", PERF_TYPE_SOFTWARE, PERF_COUNT_SW_TASK_CLOCK, -1, 0, 0, 0},
    {"page_faults", PERF_TYPE_SOFTWARE, PERF_COUNT_SW_PAGE_FAULTS, -1, 0, 0, 0},
};
#define NEV ((int)(sizeof ev / sizeof *ev))
static void pmu_open(pid_t p) {
    for (int i = 0; i < NEV; i++) {
        struct perf_event_attr a; memset(&a, 0, sizeof a);
        a.size = sizeof a; a.type = ev[i].type; a.config = ev[i].cfg; a.disabled = 1; a.enable_on_exec = 1; a.inherit = 1;
        a.exclude_kernel = ev[i].type != PERF_TYPE_SOFTWARE; a.exclude_hv = 1;
        a.read_format = PERF_FORMAT_TOTAL_TIME_ENABLED | PERF_FORMAT_TOTAL_TIME_RUNNING;
        ev[i].fd = (int)syscall(SYS_perf_event_open, &a, p, -1, -1, PERF_FLAG_FD_CLOEXEC);
        if (ev[i].fd < 0 && !a.exclude_kernel) { /* software events: retry user-only */
            a.exclude_kernel = 1; ev[i].fd = (int)syscall(SYS_perf_event_open, &a, p, -1, -1, PERF_FLAG_FD_CLOEXEC);
        }
        if (ev[i].fd < 0) ev[i].err = errno;
    }
}
static void pmu_read(int which) {
    for (int i = 0; i < NEV; i++) {
        uint64_t b[3]; double v = 0;
        if (ev[i].fd >= 0 && read(ev[i].fd, b, sizeof b) == sizeof b) v = b[2] ? (double)b[0] * ((double)b[1] / (double)b[2]) : 0;
        if (which) ev[i].v1 = v; else ev[i].v0 = v;
    }
}

/* Busy jiffies (user+nice+system) on the IUT cpus: minus the IUT's own
 * task-clock this is time stolen by unrelated processes. */
static double cpu_busy_ms(const cpu_set_t *c) {
    FILE *f = fopen("/proc/stat", "re"); if (!f) return -1;
    char l[512]; double t = 0; long hz = sysconf(_SC_CLK_TCK);
    while (fgets(l, sizeof l, f)) {
        int k; unsigned long u, n, s;
        if (sscanf(l, "cpu%d %lu %lu %lu", &k, &u, &n, &s) == 4 && l[3] != ' ' && CPU_ISSET(k, c)) t += (double)(u + n + s) * 1000.0 / (double)hz;
    }
    fclose(f);
    return t;
}
static long status_kb(pid_t p, const char *key) {
    char b[64]; snprintf(b, sizeof b, "/proc/%d/status", p);
    FILE *f = fopen(b, "re"); if (!f) return -1;
    char l[256]; long v = -1; size_t n = strlen(key);
    while (fgets(l, sizeof l, f)) if (!strncmp(l, key, n)) { v = strtol(l + n, NULL, 10); break; }
    fclose(f);
    return v;
}
static long cg_value(const char *file, const char *key) {
    char b[1024], p[700]; FILE *f = fopen("/proc/self/cgroup", "re"); if (!f) return -1;
    if (!fgets(b, 700, f)) { fclose(f); return -1; }
    fclose(f); b[strcspn(b, "\n")] = 0;
    char *c = strstr(b, "::"); if (!c) return -1;
    snprintf(p, sizeof p, "%s", c + 2);
    snprintf(b, sizeof b, "/sys/fs/cgroup%s/%s", p, file);
    if (!(f = fopen(b, "re"))) return -1;
    char l[256]; long v = -1;
    while (fgets(l, sizeof l, f)) {
        if (!key) { v = strtol(l, NULL, 10); break; }
        if (!strncmp(l, key, strlen(key)) && l[strlen(key)] == ' ') { v = strtol(l + strlen(key), NULL, 10); break; }
    }
    fclose(f);
    return v;
}
static int rd(int fd, void *b, size_t n) {
    size_t k = 0;
    while (k < n) { ssize_t r = read(fd, (char *)b + k, n - k); if (r < 0 && errno == EINTR) continue; if (r <= 0) return -1; k += (size_t)r; }
    return 0;
}
static int wr(int fd, const void *b, size_t n) {
    size_t k = 0;
    while (k < n) { ssize_t r = write(fd, (const char *)b + k, n - k); if (r < 0 && errno == EINTR) continue; if (r <= 0) return -1; k += (size_t)r; }
    return 0;
}
static char *slurp(const char *p, size_t *n) {
    FILE *f = fopen(p, "rbe"); if (!f) die(p);
    fseek(f, 0, SEEK_END); long z = ftell(f); rewind(f);
    char *b = malloc((size_t)z + 1); if (!b || fread(b, 1, (size_t)z, f) != (size_t)z) die(p);
    fclose(f); b[z] = 0; *n = (size_t)z;
    return b;
}
static FILE *outf(const char *dir, const char *n) { char b[1024]; snprintf(b, sizeof b, "%s/%s", dir, n); FILE *f = fopen(b, "wbe"); if (!f) die(b); return f; }

int main(int argc, char **argv) {
    const char *out = ".", *cfg = NULL, *chal = NULL, *cpus = NULL, *dcpus = NULL, *lcpus = NULL, *lg = NULL;
    size_t clen = 0; long iters = 0, mark = 0; double timeout = 120; int i;
    for (i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--")) { i++; break; }
        const char *o = argv[i];
        if (!strcmp(o, "--tree")) { tree = 1; continue; }
        if (i + 1 >= argc) die("missing option value");
        const char *v = argv[++i];
        if (!strcmp(o, "--out")) out = v; else if (!strcmp(o, "--cfg")) cfg = v; else if (!strcmp(o, "--chal")) chal = v;
        else if (!strcmp(o, "--clen")) clen = (size_t)atol(v); else if (!strcmp(o, "--iters")) iters = atol(v);
        else if (!strcmp(o, "--mark")) mark = atol(v); else if (!strcmp(o, "--timeout")) timeout = atof(v);
        else if (!strcmp(o, "--cpus")) cpus = v; else if (!strcmp(o, "--drv-cpus")) dcpus = v; else if (!strcmp(o, "--lg-cpus")) lcpus = v;
        else if (!strcmp(o, "--rss-ms")) rss_ms = atoi(v); else if (!strcmp(o, "--loadgen")) lg = v;
        else { errno = EINVAL; die(o); }
    }
    if (i >= argc || !cfg || !cpus) { errno = EINVAL; die("usage"); }
    char **cmd = argv + i;
    size_t cfgn, chn = 0; char *cfgb = slurp(cfg, &cfgn), *ch = chal ? slurp(chal, &chn) : NULL;
    if (!lg && chn < clen * (size_t)iters) { errno = EINVAL; die("challenge file too short"); }
    uint64_t *lat = calloc((size_t)iters + 1, 8), *mrss = calloc((size_t)mark + 1, 8);
    unsigned char *resp = calloc((size_t)iters + 1, DIGEST);
    cpu_set_t iset, dset; parse_cpus(cpus, &iset);
    if (dcpus) { parse_cpus(dcpus, &dset); sched_setaffinity(0, sizeof dset, &dset); }
    signal(SIGPIPE, SIG_IGN);
    prctl(PR_SET_TIMERSLACK, 1);

    int to[2], from[2], go[2];
    if (pipe2(to, O_CLOEXEC) || pipe2(from, O_CLOEXEC) || pipe2(go, O_CLOEXEC)) die("pipe");
    rssf = outf(out, "rss.bin");
    child = fork();
    if (child < 0) die("fork");
    if (!child) {
        setpgid(0, 0); prctl(PR_SET_PDEATHSIG, SIGKILL); prctl(PR_SET_TIMERSLACK, 50000);
        signal(SIGPIPE, SIG_DFL);
        sched_setaffinity(0, sizeof iset, &iset);
        char c; if (read(go[0], &c, 1) != 1) _exit(126);
        /* move to high fds first so 3/4 can be claimed safely */
        int a = fcntl(to[0], F_DUPFD, 100), b = fcntl(from[1], F_DUPFD, 100);
        dup2(a, 3); dup2(b, 4); close(a); close(b);
        execv(cmd[0], cmd); fprintf(stderr, "exec %s: %s\n", cmd[0], strerror(errno)); _exit(127);
    }
    setpgid(child, child);
    close(to[0]); close(from[1]); close(go[0]);
    pmu_open(child);
    t_start = now(); t_deadline = t_start + (uint64_t)(timeout * 1e9);
    if (write(go[1], "g", 1) != 1) die("go");
    pthread_t th; pthread_create(&th, NULL, sampler, NULL);

    unsigned char ready[DIGEST + 1] = {0};
    uint32_t n32 = (uint32_t)cfgn;
    int ok = wr(to[1], &n32, 4) == 0 && wr(to[1], cfgb, cfgn) == 0 && rd(from[0], ready, DIGEST) == 0 && !memcmp(ready, "RDY!", 4);
    uint64_t t_ready = now();
    uint64_t rss_ready = rss_now();
    pmu_read(0);
    double busy0 = cpu_busy_ms(&iset);
    long ndone = 0; int lg_rc = 0;
    uint64_t t_loop0 = now();
    if (ok && lg) {
        char *l = strdup(lg), *port = strstr(l, "{INFO}"), line[4096];
        if (port) { *port = 0; snprintf(line, sizeof line, "%s%s%s", l, (char *)ready + 4, port + 6); } else snprintf(line, sizeof line, "%s", l);
        char *av[64]; int n = 0; for (char *s = strtok(line, " "); s && n < 63; s = strtok(NULL, " ")) av[n++] = s;
        av[n] = NULL;
        char lo[1024]; snprintf(lo, sizeof lo, "%s/loadgen.json", out);
        pid_t lp = fork();
        if (!lp) {
            prctl(PR_SET_PDEATHSIG, SIGKILL);
            if (lcpus) { cpu_set_t ls; parse_cpus(lcpus, &ls); sched_setaffinity(0, sizeof ls, &ls); }
            int fd = open(lo, O_WRONLY | O_CREAT | O_TRUNC, 0644); dup2(fd, 1);
            execv(av[0], av); _exit(127);
        }
        int st = 0; waitpid(lp, &st, 0);
        lg_rc = WIFEXITED(st) ? WEXITSTATUS(st) : 128 + WTERMSIG(st);
    } else if (ok) {
        for (long k = 0; k < iters; k++) {
            uint64_t t0 = now();
            if (wr(to[1], ch + (size_t)k * clen, clen) || rd(from[0], resp + (size_t)k * DIGEST, DIGEST)) break;
            lat[k] = now() - t0; ndone = k + 1;
            if (k < mark) mrss[k] = rss_now();
        }
    }
    uint64_t t_end = now();
    pmu_read(1);
    double busy1 = cpu_busy_ms(&iset);
    uint64_t rss_end = rss_now();
    long hwm = status_kb(child, "VmHWM:"), swapped = status_kb(child, "VmSwap:"), threads = status_kb(child, "Threads:");
    close(to[1]); /* EOF: the IUT exits */
    int st = 0, killed_late = 0; struct rusage ru; memset(&ru, 0, sizeof ru);
    for (int w = 0;; w++) {
        pid_t r = wait4(child, &st, WNOHANG, &ru);
        if (r == child) break;
        if (w == 3000) { kill(-child, SIGKILL); killed_late = 1; }
        struct timespec ts = {0, 5000000}; nanosleep(&ts, NULL);
    }
    done = 1; pthread_join(th, NULL); fclose(rssf);
    kill(-child, SIGKILL); /* stray grandchildren */

    FILE *f = outf(out, "lat.bin"); fwrite(lat, 8, (size_t)ndone, f); fclose(f);
    f = outf(out, "resp.bin"); fwrite(resp, DIGEST, (size_t)ndone, f); fclose(f);
    f = outf(out, "mark.bin"); fwrite(mrss, 8, (size_t)(ndone < mark ? ndone : mark), f); fclose(f);
    f = outf(out, "meta.json");
    fprintf(f, "{\"ok\":%s,\"ready\":%s,\"iters_done\":%ld,\"timed_out\":%s,\"killed_late\":%s,\"loadgen_rc\":%d,\"exit_code\":%d,\"signal\":%d,",
            ok && (lg ? lg_rc == 0 : ndone == iters) && !timed_out ? "true" : "false", ok ? "true" : "false", ndone, timed_out ? "true" : "false",
            killed_late ? "true" : "false", lg_rc, WIFEXITED(st) ? WEXITSTATUS(st) : -1, WIFSIGNALED(st) ? WTERMSIG(st) : 0);
    fprintf(f, "\"ready_ns\":%lu,\"region_ns\":%lu,\"total_ns\":%lu,", t_ready - t_start, t_end - t_loop0, t_end - t_start);
    fprintf(f, "\"rss_ready_kb\":%lu,\"rss_end_kb\":%lu,\"rss_peak_sampled_kb\":%lu,\"vm_hwm_kb\":%ld,\"vm_swap_kb\":%ld,\"threads\":%ld,", rss_ready, rss_end, rss_peak_kb, hwm, swapped, threads);
    fprintf(f, "\"user_s\":%.6f,\"sys_s\":%.6f,\"maxrss_kb\":%ld,\"nvcsw\":%ld,\"nivcsw\":%ld,\"minflt\":%ld,\"majflt\":%ld,",
            (double)ru.ru_utime.tv_sec + (double)ru.ru_utime.tv_usec / 1e6, (double)ru.ru_stime.tv_sec + (double)ru.ru_stime.tv_usec / 1e6, ru.ru_maxrss, ru.ru_nvcsw, ru.ru_nivcsw, ru.ru_minflt, ru.ru_majflt);
    fprintf(f, "\"region_busy_ms\":%.1f,\"cg_oom_kill\":%ld,\"cg_peak\":%ld,\"pmu\":{", busy1 - busy0, cg_value("memory.events", "oom_kill"), cg_value("memory.peak", NULL));
    for (int k = 0; k < NEV; k++) {
        if (ev[k].err) fprintf(f, "%s\"%s\":{\"error\":\"%s\"}", k ? "," : "", ev[k].name, strerror(ev[k].err));
        else fprintf(f, "%s\"%s\":{\"boot\":%.0f,\"region\":%.0f}", k ? "," : "", ev[k].name, ev[k].v0, ev[k].v1 - ev[k].v0);
    }
    fprintf(f, "}}\n"); fclose(f);
    return 0;
}
