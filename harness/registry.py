"""Benchmark definitions: parameters, sizes per mode and scored metrics.

`procs` = independent interpreter processes, `iters` = challenges per process
(or loadgen requests per connection).  `warm` = fraction of iterations excluded
from steady-state statistics (they are still executed, verified and recorded).
"""
from dataclasses import dataclass, field

AXES = {
    "dl_ffi": "C-API, buffer protocol & FFI dispatch latency",
    "dl_control": "Pure-Python DL control plane & inference scheduler",
    "net_serve": "High-concurrency network serving, async I/O & IPC",
    "parallel_scale": "Multi-core parallelism & contention scaling",
    "mem_gc": "Memory efficiency, allocation churn & pause jitter",
    "cold_warmup": "Cold start, import graph & warm-up to peak",
}


@dataclass
class Bench:
    id: str
    axis: str
    module: str
    quick: tuple                     # (procs, iters)
    full: tuple
    cfg: dict = field(default_factory=dict)
    clen: int = 32
    kind: str = "lockstep"           # lockstep | serve | cold
    cores: int = 1                   # physical cores given to the interpreter
    smt: bool = True                 # include SMT siblings (False: one logical cpu per core)
    warm: float = 0.3
    tree: bool = False               # sum RSS over child processes
    ext: str = ""                    # "", "full", "stable"
    eco: tuple = ()                  # required third-party imports; makes the bench unscored
    memlimit_mb: int = 0
    golden: str = ""                 # share the golden digests of another bench
    calls: int = 0                   # native calls per iteration, for ns/call
    scored: tuple = ()               # metric names that count towards the axis score
    guard: tuple = ()                # not scored, but checked against the metric floor
    primary: str = ""                # metric used by the orthogonality audit
    quick_cfg: dict = field(default_factory=dict)
    lg: dict = field(default_factory=dict)
    timeout: int = 240
    marks: int = 0
    full_only: bool = False


HIGHER = {"rate_steady", "rate_total", "efficiency", "docs_per_s", "ipc", "cpu_util"}     # everything else: lower is better

B = [
    # ---- axis 1
    Bench("ffi_dispatch", "dl_ffi", "dl_ffi", (3, 60), (10, 250), dict(kind="dispatch", reps=12), ext="full",
          calls=12 * 48 * 5, scored=("mean_us",), primary="mean_us"),
    Bench("ffi_buffer", "dl_ffi", "dl_ffi", (3, 60), (10, 250), dict(kind="buffer", reps=24), ext="full",
          calls=24 * 32 * 5, scored=("mean_us",), primary="mean_us"),
    Bench("ffi_dispatch_stable", "dl_ffi", "dl_ffi", (1, 60), (5, 250), dict(kind="dispatch", reps=12), ext="stable",
          calls=12 * 48 * 5, golden="ffi_dispatch", primary="mean_us"),
    # ---- axis 2
    Bench("sched_step", "dl_control", "schedstep", (3, 1200), (10, 4000),
          dict(max_running=1024, budget=4096, blocks=9000, chunk=512), clen=2048, scored=("p50_us", "p99_us"), primary="p50_us"),
    Bench("kv_radix", "dl_control", "kvradix", (3, 1000), (10, 4000), dict(blocks=60000, batch=16), clen=16 * 2 * 48,
          scored=("p50_us", "p99_us"), primary="p50_us"),
    Bench("autograd_dag", "dl_control", "autograd", (3, 300), (10, 1500), dict(width=12, depth=14), clen=128,
          scored=("p50_us", "p99_us"), primary="p50_us"),
    # ---- axis 3
    Bench("sse_stream", "net_serve", "net_serve", (3, 3), (10, 12), dict(mode="sse"), kind="serve",
          lg=dict(mode="sse", conns=256, max_tokens=48, probe_us=5000), scored=("rate_steady", "itl_p99_us"), primary="rate_steady"),
    Bench("sse_stream_2k", "net_serve", "net_serve", (1, 1), (5, 3), dict(mode="sse"), kind="serve",
          lg=dict(mode="sse", conns=2048, max_tokens=48, probe_us=5000), primary="rate_steady", full_only=True),
    Bench("http_rpc", "net_serve", "net_serve", (3, 60), (10, 250), dict(mode="rpc", uds=True), kind="serve",
          lg=dict(mode="rpc", conns=128, probe_us=5000), scored=("rate_steady", "lat_p99_us"), primary="rate_steady"),
    Bench("ipc_fanout", "net_serve", "ipc", (3, 500), (10, 2500), dict(workers=2, batch=48), clen=48 * 2 * 32, cores=2, tree=True,
          scored=("p50_us", "p99_us"), primary="p50_us"),
    # ---- axis 4 (thread counts are expanded below)
    # ---- axis 5
    Bench("mem_churn", "mem_gc", "memchurn", (3, 2500), (10, 8000), dict(live=200000, churn=20), marks=1,
          scored=("rss_peak_mb", "rss_steady_mb", "bytes_per_live", "p999_us", "tail1pct_us"), guard=("mean_us",), primary="rss_steady_mb"),
    Bench("mem_constrained", "mem_gc", "memchurn", (2, 2500), (5, 8000), dict(live=200000, churn=20), marks=1, memlimit_mb=144,
          golden="mem_churn", scored=("slowdown",), primary="slowdown"),
    # ---- axis 6
    Bench("cold_import", "cold_warmup", "coldimport", (3, 1), (10, 1), dict(modules=250, pyc=False), kind="cold", ext="full", warm=0.0,
          scored=("boot_ms",), primary="boot_ms"),
    Bench("warm_import", "cold_warmup", "coldimport", (1, 1), (10, 1), dict(modules=250, pyc=True), kind="cold", ext="full", warm=0.0,
          golden="cold_import", primary="boot_ms"),
    Bench("warmup_curve", "cold_warmup", "warmup", (2, 300), (10, 1000), {}, clen=96, warm=0.8,
          scored=("first5_us", "cum100_ms"), primary="cum100_ms"),
    # ---- real libraries (reported, unscored)
    Bench("eco_numpy", "dl_ffi", "eco", (1, 60), (5, 400), dict(kind="numpy", reps=12), eco=("numpy",), calls=12 * 16 * 8, primary="mean_us"),
    Bench("eco_torch_cpu", "dl_ffi", "eco", (1, 60), (5, 400), dict(kind="torch", device="cpu", reps=3), eco=("torch", "numpy"), calls=3 * 16 * 3, primary="mean_us", timeout=300),
    Bench("eco_torch_cuda", "dl_ffi", "eco", (1, 60), (5, 400), dict(kind="torch", device="cuda", reps=3), eco=("torch", "numpy"), calls=3 * 16 * 3,
          golden="eco_torch_cpu", primary="mean_us", timeout=300),
    Bench("eco_aiohttp_sse", "net_serve", "eco", (1, 2), (5, 8), dict(kind="aiohttp"), kind="serve", eco=("aiohttp",),
          lg=dict(mode="sse", conns=256, max_tokens=48, probe_us=5000), primary="rate_steady"),
    Bench("eco_uvicorn_sse", "net_serve", "eco", (1, 2), (5, 8), dict(kind="uvicorn"), kind="serve", eco=("uvicorn",),
          lg=dict(mode="sse", conns=256, max_tokens=48, probe_us=5000), primary="rate_steady"),
    Bench("eco_msgspec_rpc", "net_serve", "eco", (1, 40), (5, 250), dict(kind="msgspec", mode="rpc", uds=True), kind="serve", eco=("msgspec",),
          lg=dict(mode="rpc", conns=128, probe_us=5000), primary="rate_steady"),
    Bench("eco_zmq_ipc", "net_serve", "eco", (1, 300), (5, 2500), dict(kind="zmq", batch=32), clen=32 * 64, cores=2, tree=True, eco=("zmq",), primary="p50_us"),
]


def thread_counts(ncores):
    return sorted({t for t in (1, 2, 4, ncores) if t <= ncores})


def benches(ncores):
    out = list(B)
    ts = thread_counts(ncores)
    for kind in ("preproc", "contended"):
        for t in ts:
            # scored: absolute T_1 on private data, absolute T_N on both variants.  contended T_1 is only
            # the reference for its efficiency (it is redundant with preproc T_1).  Efficiency itself is
            # reported but never scored: a slow T_1 would inflate it.
            ends = t == ts[-1] or (t == ts[0] and kind == "preproc")
            out.append(Bench(f"par_{kind}_t{t}", "parallel_scale", "parallel", (3 if ends else 1, 24), (10 if ends else 5, 80),
                             dict(kind=kind, threads=t, docs=32, words=70), cores=ncores, smt=False, golden="" if t == 1 else f"par_{kind}_t1",
                             scored=("mean_us",) if ends else (), primary="mean_us"))
    order = list(AXES)
    return sorted(out, key=lambda b: (order.index(b.axis), bool(b.eco)))
