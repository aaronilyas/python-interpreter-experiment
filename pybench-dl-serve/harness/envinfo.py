"""Hardware/OS discovery -> env_manifest.json (no host name, user or paths outside the repo)."""
import glob
import json
import os
import platform
import re
import shutil
import subprocess
from pathlib import Path


def rd(p, d=None):
    try:
        return Path(p).read_text().strip()
    except OSError:
        return d


def out(*cmd):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
        return r.stdout.strip() if r.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def physical_cores():
    """[[cpu, sibling...], ...] for cpus this process may use."""
    seen = {}
    for c in sorted(os.sched_getaffinity(0)):
        t = f"/sys/devices/system/cpu/cpu{c}/topology/"
        seen.setdefault((rd(t + "physical_package_id"), rd(t + "core_id")), []).append(c)
    return list(seen.values())


def cpu_model():
    m = re.search(r"model name\s*:\s*(.*)", rd("/proc/cpuinfo", ""))
    return m[1] if m else platform.processor()


def manifest():
    caches = {}
    for d in glob.glob("/sys/devices/system/cpu/cpu0/cache/index*"):
        k = "L" + rd(d + "/level", "?") + {"Data": "d", "Instruction": "i"}.get(rd(d + "/type"), "")
        caches[k] = {"size": rd(d + "/size"), "shared_cpus": rd(d + "/shared_cpu_list")}
    cf = "/sys/devices/system/cpu/cpu0/cpufreq/"
    mem = dict(re.findall(r"(\w+):\s+(\d+) kB", rd("/proc/meminfo", "")))
    paranoid = int(rd("/proc/sys/kernel/perf_event_paranoid", "99"))
    gpu = out("nvidia-smi", "--query-gpu=name,driver_version,memory.total,compute_cap", "--format=csv,noheader")
    cores = physical_cores()
    cg = rd(f"/sys/fs/cgroup/user.slice/user-{os.getuid()}.slice/user@{os.getuid()}.service/cgroup.controllers", "")
    limits = []
    if not shutil.which("perf"):
        limits.append("`perf` binary not installed: counters are read with perf_event_open(2) directly in native/pbdrv.c")
    if paranoid >= 2:
        limits.append(f"perf_event_paranoid={paranoid}: user-space-only hardware counters (kernel time is still in sys CPU time)")
    if paranoid >= 3:
        limits.append("perf_event_paranoid>=3: hardware counters unavailable")
    rt = out("sh", "-c", "ulimit -r")
    if rt in ("0", None):
        limits.append("RLIMIT_RTPRIO=0: chrt/SCHED_FIFO unavailable, runs use SCHED_OTHER with CPU pinning and an interference gate")
    gov = rd(cf + "scaling_governor")
    if gov != "performance":
        limits.append(f"cpufreq governor is '{gov}' and cannot be changed without root: effective GHz is recorded per run from cycles/ref_cycles")
    if "cpuset" not in cg:
        limits.append("cgroup cpuset controller not delegated: other processes cannot be excluded from benchmark cores, only detected")
    return {
        "cpu": {"model": cpu_model(), "physical_cores": len(cores), "logical_cpus": os.cpu_count(), "core_siblings": cores,
                "smt": rd("/sys/devices/system/cpu/smt/active") == "1", "caches": caches,
                "numa_nodes": len(glob.glob("/sys/devices/system/node/node[0-9]*")),
                "freq": {"driver": rd(cf + "scaling_driver"), "governor": gov, "epp": rd(cf + "energy_performance_preference"),
                         "min_khz": rd(cf + "cpuinfo_min_freq"), "max_khz": rd(cf + "cpuinfo_max_freq"), "base_khz": rd(cf + "base_frequency"),
                         "no_turbo": rd("/sys/devices/system/cpu/intel_pstate/no_turbo")}},
        "memory": {"total_mb": int(mem.get("MemTotal", 0)) // 1024, "swap_mb": int(mem.get("SwapTotal", 0)) // 1024,
                   "thp": rd("/sys/kernel/mm/transparent_hugepage/enabled")},
        "os": {"kernel": platform.release(), "arch": platform.machine(), "libc": " ".join(platform.libc_ver()),
               "distro": (re.search(r'PRETTY_NAME="?([^"\n]*)', rd("/etc/os-release", "")) or [None, None])[1], "aslr": rd("/proc/sys/kernel/randomize_va_space")},
        "gpu": {"nvidia_smi": gpu, "nvcc": out("nvcc", "--version")} if gpu else None,
        "tools": {t: bool(shutil.which(t)) for t in ("perf", "taskset", "numactl", "chrt", "systemd-run", "gcc", "clang", "rustc")},
        "compilers": {"gcc": (out("gcc", "--version") or "").split("\n")[0], "clang": (out("clang", "--version") or "").split("\n")[0]},
        "perf_event_paranoid": paranoid, "cgroup_controllers_delegated": cg.split(), "limitations": limits,
    }


if __name__ == "__main__":
    print(json.dumps(manifest(), indent=1))
