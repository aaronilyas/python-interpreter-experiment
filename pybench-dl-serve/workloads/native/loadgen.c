/* loadgen - epoll HTTP/1.1 client that verifies every byte that matters.
 *
 *   loadgen --mode sse|rpc --addr tcp:PORT|unix:PATH --conns N --reqs R
 *           --seed S --vseed V --max-tokens M [--probe-us 5000]
 *
 * It independently recomputes each token stream / checksum, so a server that
 * drops, reorders, duplicates or shortcuts work fails (`bad` > 0, exit 1).
 * All latencies come from this process' clock.  Prints one JSON object.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/epoll.h>
#include <sys/prctl.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

#define M31 0x7fffffffu
#define VOCAB 50257u
#define BUFSZ 65536
static uint64_t now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec; }
static void die(const char *m) { fprintf(stderr, "loadgen: %s: %s\n", m, strerror(errno)); exit(2); }
static uint32_t lcg(uint32_t *s) { *s = (uint32_t)(((uint64_t)*s * 1103515245u + 12345u) & M31); return *s >> 8; }

typedef struct {
    int fd, id, probe;
    long k;                 /* requests completed */
    char rb[BUFSZ]; size_t rn;
    char wb[8192]; size_t wn, wo;
    /* response parse state */
    int in_body, chunked, status; long clen, crem; int cstate;
    char ev[8192]; size_t en;
    /* expectation */
    uint32_t s; long want, got; uint32_t want_ck; int want_status, binary, sawdone;
    uint64_t t_send, t_last; int rng_init; uint32_t rng;
} Conn;

static int ep, sse, nconn = 256; static long reqs = 2, max_tok = 64; static uint32_t seed = 1, vseed = 1;
static const char *addr; static uint64_t probe_us = 0;
static long total_ev, bad, done_conn, done_req, clumped, ev_in_read, errs422;
static char badmsg[400];
typedef struct { uint64_t *v; size_t n, cap; } Vec;
static Vec ts, ttft, itl, itl_at, ttft_at, lat, lat_at, probe;
static void push(Vec *v, uint64_t x) { if (v->n == v->cap) { v->cap = v->cap ? v->cap * 2 : 4096; v->v = realloc(v->v, v->cap * 8); if (!v->v) die("oom"); } v->v[v->n++] = x; }
static void fail(Conn *c, const char *m) { if (!bad++) snprintf(badmsg, sizeof badmsg, "conn %d req %ld: %s; got '%.120s'", c->id, c->k, m, c->ev); }

static int dial(void) {
    int fd;
    if (!strncmp(addr, "unix:", 5)) {
        struct sockaddr_un a = {.sun_family = AF_UNIX}; snprintf(a.sun_path, sizeof a.sun_path, "%s", addr + 5);
        fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
        for (int i = 0; connect(fd, (void *)&a, sizeof a); i++) { if (i > 2000) die("connect unix"); usleep(1000); }
    } else {
        struct sockaddr_in a = {.sin_family = AF_INET, .sin_port = htons((uint16_t)atoi(addr + 4)), .sin_addr.s_addr = htonl(INADDR_LOOPBACK)};
        fd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
        for (int i = 0; connect(fd, (void *)&a, sizeof a); i++) { if (i > 2000) die("connect tcp"); usleep(1000); }
        int one = 1; setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
    }
    return fd;
}

/* vocabulary: must match workloads/net_common.py:token_text */
static int tok_text(uint32_t tok, char *o) {
    uint32_t x = (uint32_t)(((uint64_t)tok * 7919u + vseed) % 1000003u); int n = 0;
    o[n++] = ' ';
    do { o[n++] = (char)('a' + x % 26); x /= 26; } while (x);
    if (tok % 16 == 0) o[n++] = '\n';
    if (tok % 16 == 1) { o[n++] = (char)0xc3; o[n++] = (char)0xa9; } /* e-acute */
    if (tok % 16 == 2) o[n++] = '"';
    o[n] = 0;
    return n;
}
/* decode a JSON string starting after its opening quote */
static int json_str(const char *p, const char *end, char *o, int cap) {
    int n = 0;
    while (p < end && *p != '"' && n < cap - 4) {
        if (*p != '\\') { o[n++] = *p++; continue; }
        if (++p >= end) return -1;
        char c = *p++;
        if (c == 'n') o[n++] = '\n'; else if (c == 't') o[n++] = '\t'; else if (c == 'u') {
            if (end - p < 4) return -1;
            char h[5] = {p[0], p[1], p[2], p[3], 0}; unsigned u = (unsigned)strtoul(h, NULL, 16); p += 4;
            if (u < 0x80) o[n++] = (char)u; else if (u < 0x800) { o[n++] = (char)(0xc0 | u >> 6); o[n++] = (char)(0x80 | (u & 63)); } else return -1;
        } else o[n++] = c;
    }
    if (p >= end) return -1;
    o[n] = 0;
    return n;
}
#define HDRS "Host: localhost\r\nUser-Agent: pb-loadgen/1.0\r\nAccept: */*\r\nAccept-Encoding: identity\r\nAuthorization: Bearer sk-bench-0123456789abcdef\r\ntraceparent: 00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01\r\nX-Request-Id: c%d-%ld\r\n"

static void build(Conn *c) {
    char b[7000]; int n = 0;
    if (!c->rng_init) { c->rng = (seed ^ ((uint32_t)c->id * 2654435761u)) & M31; c->rng_init = 1; }
    c->want = c->got = 0; c->sawdone = 0; c->want_status = 200; c->binary = 0; c->in_body = 0; c->en = 0; c->cstate = 0;
    if (c->probe) { c->wn = (size_t)snprintf(c->wb, sizeof c->wb, "GET /health HTTP/1.1\r\n" HDRS "\r\n", c->id, c->k); goto send; }
    if (sse) {
        uint32_t s = lcg(&c->rng) & M31; c->s = s; c->want = max_tok / 2 + lcg(&c->rng) % max_tok;
        n += snprintf(b + n, sizeof b - (size_t)n, "{\"id\":\"r-%d-%ld\",\"model\":\"pb-7b\",\"prompt_ids\":[", c->id, c->k);
        for (int i = 0; i < 16; i++) { uint32_t t = lcg(&c->rng) % VOCAB; c->s = (uint32_t)(((uint64_t)c->s * 31 + t) & M31); n += snprintf(b + n, sizeof b - (size_t)n, i ? ",%u" : "%u", t); }
        n += snprintf(b + n, sizeof b - (size_t)n, "],\"max_tokens\":%ld,\"seed\":%u,\"stream\":true}", c->want, s);
        c->wn = (size_t)snprintf(c->wb, sizeof c->wb, "POST /v1/completions HTTP/1.1\r\n" HDRS "Content-Type: application/json\r\nContent-Length: %d\r\n\r\n%s", c->id, c->k, n, b);
    } else if (c->k & 1) {
        c->binary = 1; uint32_t id = lcg(&c->rng), cnt = 192 + lcg(&c->rng) % 128, sum = 0, v;
        char *h = b; uint32_t hd[3] = {id, cnt, 7}; memcpy(h, "PBQ1", 4); memcpy(h + 4, hd, 12); n = 16;
        for (uint32_t i = 0; i < cnt; i++) { v = lcg(&c->rng); sum += v; memcpy(h + n, &v, 4); n += 4; }
        c->want_ck = sum & M31; c->s = id;
        int k = snprintf(c->wb, sizeof c->wb, "POST /v1/bin HTTP/1.1\r\n" HDRS "Content-Type: application/x-pb\r\nContent-Length: %d\r\n\r\n", c->id, c->k, n);
        memcpy(c->wb + k, b, (size_t)n); c->wn = (size_t)(k + n);
    } else {
        uint32_t ck = 7, r = lcg(&c->rng); int invalid = r % 16 == 0; char w[32];
        n += snprintf(b + n, sizeof b - (size_t)n, "{\"id\":\"r-%d-%ld\",\"model\":\"pb-7b\",\"messages\":[", c->id, c->k);
        for (int m = 0; m < 3; m++) {
            uint32_t chars = 0, words = 8 + lcg(&c->rng) % 24;
            n += snprintf(b + n, sizeof b - (size_t)n, "%s{\"role\":\"%s\",\"content\":\"", m ? "," : "", m == 0 ? "system" : m == 1 ? "user" : "assistant");
            for (uint32_t i = 0; i < words; i++) {
                uint32_t t = lcg(&c->rng) % VOCAB; tok_text(t, w);
                for (char *p = w; *p; p++) {
                    if ((*p & 0xc0) != 0x80) chars++;
                    if (*p == '\n') { b[n++] = '\\'; b[n++] = 'n'; } else if (*p == '"') { b[n++] = '\\'; b[n++] = '"'; } else b[n++] = *p;
                }
            }
            b[n++] = '"'; b[n++] = '}';
            ck = (uint32_t)(((uint64_t)ck * 31 + chars) & M31);
        }
        uint32_t mt = 1 + lcg(&c->rng) % 2048;
        n += snprintf(b + n, sizeof b - (size_t)n, "],\"temperature\":%s,\"top_p\":0.95,\"max_tokens\":%u,\"stop\":[\"\\n\\n\",\"###\"],\"logit_bias\":{\"50256\":-100.0,\"13\":1.5},\"stream\":false,\"ids\":[", invalid ? "9.5" : "0.7", mt);
        ck = (uint32_t)(((uint64_t)ck * 31 + mt) & M31);
        for (int i = 0; i < 32; i++) { uint32_t t = lcg(&c->rng) % VOCAB; ck = (uint32_t)(((uint64_t)ck * 31 + t) & M31); n += snprintf(b + n, sizeof b - (size_t)n, i ? ",%u" : "%u", t); }
        n += snprintf(b + n, sizeof b - (size_t)n, "]}");
        c->want_ck = ck; if (invalid) c->want_status = 422;
        c->wn = (size_t)snprintf(c->wb, sizeof c->wb, "POST /v1/chat HTTP/1.1\r\n" HDRS "Content-Type: application/json\r\nContent-Length: %d\r\n\r\n", c->id, c->k, n);
        if (c->wn + (size_t)n > sizeof c->wb) die("request too large");
        memcpy(c->wb + c->wn, b, (size_t)n); c->wn += (size_t)n;
    }
send:
    c->t_send = c->t_last = now();
    /* requests are far smaller than the socket buffer and the connection is idle: a short write is an error */
    if (send(c->fd, c->wb, c->wn, MSG_NOSIGNAL) != (ssize_t)c->wn) die("send");
}

static void sse_event(Conn *c, uint64_t t, int *nread) {
    /* c->ev holds one "data: ..." line */
    if (strncmp(c->ev, "data: ", 6)) { fail(c, "malformed event"); return; }
    if (!strncmp(c->ev + 6, "[DONE]", 6)) { c->sawdone = 1; if (c->got != c->want) fail(c, "wrong token count"); return; }
    char *p = strstr(c->ev, "\"content\":"); char got[64], want[64];
    if (!p) { fail(c, "no content"); return; }
    p += 10; while (*p == ' ') p++;
    int n = *p == '"' ? json_str(p + 1, c->ev + c->en, got, sizeof got) : -1;
    uint32_t tok = lcg(&c->s) % VOCAB; int m = tok_text(tok, want);
    if (n != m || memcmp(got, want, (size_t)m)) { fail(c, "wrong token text"); return; }
    if (c->got == 0) { push(&ttft, t - c->t_send); push(&ttft_at, (uint64_t)total_ev); }
    else { push(&itl, t - c->t_last); push(&itl_at, (uint64_t)total_ev); }
    c->t_last = t; c->got++; total_ev++; push(&ts, t);
    if ((*nread)++) clumped++;
    ev_in_read++;
}
static void body_bytes(Conn *c, const char *p, size_t n, uint64_t t, int *nread) {
    if (!sse || c->probe) { if (c->en + n < sizeof c->ev) { memcpy(c->ev + c->en, p, n); c->en += n; c->ev[c->en] = 0; } return; }
    for (size_t i = 0; i < n; i++) {
        if (p[i] == '\n') { if (c->en) { c->ev[c->en] = 0; sse_event(c, t, nread); c->en = 0; } }
        else if (c->en < sizeof c->ev - 1) c->ev[c->en++] = p[i];
    }
}
static int finish(Conn *c, uint64_t t) { /* one response complete */
    if (c->probe) { push(&probe, t - c->t_send); if (c->status != 200 || strncmp(c->ev, "ok", 2)) fail(c, "bad probe"); c->k++; return 1; }
    if (c->status != c->want_status) fail(c, "wrong status");
    else if (sse) { if (!c->sawdone) fail(c, "stream ended without [DONE]"); }
    else {
        if (c->status == 422) errs422++;
        else if (c->binary) {
            uint32_t h[3]; if (c->en != 16 || memcmp(c->ev, "PBR1", 4)) fail(c, "bad binary frame");
            else { memcpy(h, c->ev + 4, 12); if (h[0] != c->s || h[2] != c->want_ck) fail(c, "wrong binary checksum"); }
        } else { char *p = strstr(c->ev, "\"checksum\":"); if (!p || strtoul(p + 11, NULL, 10) != c->want_ck) fail(c, "wrong checksum"); }
        push(&lat, t - c->t_send); push(&lat_at, (uint64_t)total_ev); total_ev++; push(&ts, t);
    }
    c->k++; done_req++;
    return 1;
}
/* consume parsed bytes; returns 1 when a full response was handled */
static int parse(Conn *c, uint64_t t, int *nread) {
    size_t i = 0; int fin = 0;
    if (!c->in_body) {
        char *e = memmem(c->rb, c->rn, "\r\n\r\n", 4);
        if (!e) return 0;
        *e = 0; c->status = atoi(c->rb + 9); c->clen = -1; c->chunked = 0;
        for (char *l = strstr(c->rb, "\r\n"); l; l = strstr(l + 2, "\r\n")) {
            if (!strncasecmp(l + 2, "content-length:", 15)) c->clen = atol(l + 17);
            else if (!strncasecmp(l + 2, "transfer-encoding:", 18)) c->chunked = 1;
        }
        if (c->clen < 0 && !c->chunked) { snprintf(c->ev, sizeof c->ev, "%s", c->rb); fail(c, "no framing"); return -1; }
        i = (size_t)(e - c->rb) + 4; c->in_body = 1; c->cstate = 0; c->crem = c->clen; c->en = 0;
    }
    if (!c->chunked) {
        size_t n = c->rn - i; if ((long)n > c->crem) n = (size_t)c->crem;
        body_bytes(c, c->rb + i, n, t, nread); i += n; c->crem -= (long)n; if (!c->crem) fin = 1;
    } else while (i < c->rn && !fin) {
        if (c->cstate == 0) { /* size line */
            char *e = memmem(c->rb + i, c->rn - i, "\r\n", 2); if (!e) break;
            c->crem = strtol(c->rb + i, NULL, 16); i = (size_t)(e - c->rb) + 2; c->cstate = c->crem ? 1 : 3;
        } else if (c->cstate == 1) {
            size_t n = c->rn - i; if ((long)n > c->crem) n = (size_t)c->crem;
            body_bytes(c, c->rb + i, n, t, nread); i += n; c->crem -= (long)n; if (!c->crem) c->cstate = 2;
        } else { if (c->rn - i < 2) break; i += 2; if (c->cstate == 3) fin = 1; c->cstate = 0; }
    }
    memmove(c->rb, c->rb + i, c->rn - i); c->rn -= i;
    return fin ? finish(c, t) : 0;
}
static int cmp(const void *a, const void *b) { uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b; return x < y ? -1 : x > y; }
/* percentiles over samples whose arrival index is within the steady window */
static void pct(const char *name, Vec *v, Vec *at, double lo, double hi) {
    uint64_t *b = malloc((v->n + 1) * 8); size_t n = 0;
    for (size_t i = 0; i < v->n; i++) if (!at || (at->v[i] >= (uint64_t)(lo * (double)total_ev) && at->v[i] <= (uint64_t)(hi * (double)total_ev))) b[n++] = v->v[i];
    qsort(b, n, 8, cmp);
#define P(q) (n ? (double)b[(size_t)(q * (double)(n - 1))] / 1e3 : -1.0)
    printf("\"%s_us\":{\"n\":%zu,\"p50\":%.1f,\"p95\":%.1f,\"p99\":%.1f,\"p999\":%.1f,\"max\":%.1f},", name, n, P(.5), P(.95), P(.99), P(.999), P(1.0));
    free(b);
}
int main(int argc, char **argv) {
    for (int i = 1; i + 1 < argc; i += 2) {
        const char *o = argv[i], *v = argv[i + 1];
        if (!strcmp(o, "--mode")) sse = !strcmp(v, "sse"); else if (!strcmp(o, "--addr")) addr = v; else if (!strcmp(o, "--conns")) nconn = atoi(v);
        else if (!strcmp(o, "--reqs")) reqs = atol(v); else if (!strcmp(o, "--seed")) seed = (uint32_t)strtoul(v, 0, 10) & M31; else if (!strcmp(o, "--vseed")) vseed = (uint32_t)strtoul(v, 0, 10);
        else if (!strcmp(o, "--max-tokens")) max_tok = atol(v); else if (!strcmp(o, "--probe-us")) probe_us = strtoull(v, 0, 10); else { errno = EINVAL; die(o); }
    }
    prctl(PR_SET_TIMERSLACK, 1);
    ep = epoll_create1(EPOLL_CLOEXEC);
    int n = nconn + (probe_us ? 1 : 0);
    Conn *cs = calloc((size_t)n, sizeof *cs); if (!cs) die("oom");
    for (int i = 0; i < n; i++) {
        cs[i].fd = dial(); cs[i].id = i; cs[i].probe = i == nconn;
        struct epoll_event e = {.events = EPOLLIN, .data.ptr = &cs[i]}; if (epoll_ctl(ep, EPOLL_CTL_ADD, cs[i].fd, &e)) die("epoll_ctl");
    }
    uint64_t t0 = now(), probe_next = probe_us ? t0 : UINT64_MAX; int probe_idle = 1;
    for (int i = 0; i < nconn; i++) build(&cs[i]);
    struct epoll_event es[512];
    while (done_conn < nconn && bad < 50) {
        uint64_t t = now();
        if (probe_idle && t >= probe_next) { build(&cs[nconn]); probe_idle = 0; }
        struct timespec to = {1, 0};
        if (probe_us && probe_idle) { uint64_t d = probe_next > t ? probe_next - t : 0; to.tv_sec = 0; to.tv_nsec = (long)(d < 999999999 ? d : 999999999); }
        int k = epoll_pwait2(ep, es, 512, &to, NULL);
        if (k < 0) { if (errno == EINTR) continue; die("epoll_wait"); }
        for (int i = 0; i < k; i++) {
            Conn *c = es[i].data.ptr;
            ssize_t r = recv(c->fd, c->rb + c->rn, BUFSZ - 1 - c->rn, MSG_DONTWAIT);
            if (r < 0 && (errno == EAGAIN || errno == EINTR)) continue;
            if (r <= 0) { fail(c, r ? "socket error" : "server closed connection"); epoll_ctl(ep, EPOLL_CTL_DEL, c->fd, NULL); done_conn++; continue; }
            uint64_t tr = now(); c->rn += (size_t)r; c->rb[c->rn] = 0; int nr = 0;
            if (parse(c, tr, &nr) == 1) {
                if (c->probe) { probe_idle = 1; probe_next = now() + probe_us * 1000; }
                else if (c->k < reqs) build(c);
                else done_conn++;
            }
        }
    }
    uint64_t t1 = now();
    size_t a = (size_t)(0.4 * (double)ts.n), b = (size_t)(0.9 * (double)ts.n);
    double steady = ts.n > 100 && ts.v[b] > ts.v[a] ? (double)(b - a) / ((double)(ts.v[b] - ts.v[a]) / 1e9) : 0;
    printf("{\"events\":%ld,\"requests\":%ld,\"bad\":%ld,\"wall_s\":%.6f,\"rate_total\":%.2f,\"rate_steady\":%.2f,\"clumped_frac\":%.5f,\"n422\":%ld,",
           total_ev, done_req, bad, (double)(t1 - t0) / 1e9, (double)total_ev / ((double)(t1 - t0) / 1e9), steady, total_ev && sse ? (double)clumped / (double)total_ev : 0.0, errs422);
    if (sse) { pct("ttft", &ttft, &ttft_at, .0, 1.0); pct("itl", &itl, &itl_at, .4, .9); } else pct("lat", &lat, &lat_at, .4, .9);
    pct("probe", &probe, NULL, 0, 1);
    for (char *p = badmsg; *p; p++) if (*p == '"' || *p == '\\' || (unsigned char)*p < 32) *p = '\'';
    printf("\"conns\":%d,\"first_bad\":\"%s\"}\n", nconn, badmsg);
    return bad ? 1 : 0;
}
