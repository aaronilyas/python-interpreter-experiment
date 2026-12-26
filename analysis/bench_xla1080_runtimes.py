#!/usr/bin/env python3
"""Cross-runtime benchmark and adoption gate for `xla1080` across CPython builds.

Measures native FFI dispatch, 134M 4-bit Transformer wall-vs-GPU overhead,
multi-threaded pure-Python BPE tokenization/collation overlapped with GPU
`train_step` (both `AdamW8Bit` and `AdamW8BitCpuOffload`), and GPU VRAM / Host
RSS memory safety across the five Gate-0-passing CPython configurations:

  1. `cp314`          - CPython 3.14 (GIL, adoption gate baseline)
  2. `cp315`          - CPython 3.15 (GIL)
  3. `cp315-jit`      - CPython 3.15 with `PYTHON_JIT=1`
  4. `cp315-mimalloc` - CPython 3.15 with `PYTHONMALLOC=mimalloc`
  5. `cp315t`         - CPython 3.15t free-threaded (`sys._is_gil_enabled() == False`)

PyPy and GraalPy are intentionally skipped (failed Gate 0 native C-API checks in
`results/ORTHOGONALITY_REPORT.md`).

Modes
-----
Worker mode (runs inside one target interpreter):
    python analysis/bench_xla1080_runtimes.py \\
        --worker --label cp315t --iters 10 --warmup 3 --json-out /tmp/cp315t.json

Driver mode (default; runs selected runtimes SERIALLY, one GPU process at a time):
    python3 analysis/bench_xla1080_runtimes.py \\
        --wheel-dir /path/to/wheels --out results/xla1080_runtimes.json
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gc
import importlib.util
import json
import math
import os
import queue
import random
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

MIB = 1024.0 * 1024.0
DEFAULT_ENVS_DIR = Path("/home/aaron/python-interpreter-experiment/.envs")
DEFAULT_PYTHON_REPO = Path("/home/aaron/XLA-and-Deep-Learning-Library-for-1080-Python")

# Adoption gate thresholds (vs cp314 baseline)
GATE_MIN_GAIN_PCT = 8.0
GATE_MAX_VRAM_REGRESSION_MIB = 0.5
GATE_MAX_EXTRA_RSS_MIB = 64.0


@dataclass(frozen=True)
class RuntimeSpec:
    label: str
    env_name: str
    env_vars: Tuple[Tuple[str, str], ...]
    expect_gil_disabled: bool
    wheel_tag: str  # cp314, cp315, cp315t
    description: str


RUNTIME_SPECS: Tuple[RuntimeSpec, ...] = (
    RuntimeSpec(
        label="cp314",
        env_name="cp314",
        env_vars=(),
        expect_gil_disabled=False,
        wheel_tag="cp314",
        description="CPython 3.14 (GIL, baseline)",
    ),
    RuntimeSpec(
        label="cp315",
        env_name="cp315",
        env_vars=(),
        expect_gil_disabled=False,
        wheel_tag="cp315",
        description="CPython 3.15 (GIL)",
    ),
    RuntimeSpec(
        label="cp315-jit",
        env_name="cp315",
        env_vars=(("PYTHON_JIT", "1"),),
        expect_gil_disabled=False,
        wheel_tag="cp315",
        description="CPython 3.15 + experimental JIT",
    ),
    RuntimeSpec(
        label="cp315-mimalloc",
        env_name="cp315",
        env_vars=(("PYTHONMALLOC", "mimalloc"),),
        expect_gil_disabled=False,
        wheel_tag="cp315",
        description="CPython 3.15 + PYTHONMALLOC=mimalloc",
    ),
    RuntimeSpec(
        label="cp315t",
        env_name="cp315t",
        env_vars=(),
        expect_gil_disabled=True,
        wheel_tag="cp315t",
        description="CPython 3.15t (free-threaded, no-GIL)",
    ),
)

RUNTIME_BY_LABEL: Dict[str, RuntimeSpec] = {spec.label: spec for spec in RUNTIME_SPECS}


# ---------------------------------------------------------------------------
# Process & system helpers
# ---------------------------------------------------------------------------


def read_proc_status_mib() -> Dict[str, Optional[float]]:
    """Read Linux `/proc/self/status` VmHWM and VmRSS in MiB."""
    out: Dict[str, Optional[float]] = {"vmhwm_mib": None, "vmrss_mib": None}
    status_path = Path("/proc/self/status")
    if not status_path.exists():
        return out
    try:
        for line in status_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmHWM:"):
                parts = line.split()
                if len(parts) >= 2:
                    out["vmhwm_mib"] = int(parts[1]) / 1024.0
            elif line.startswith("VmRSS:"):
                parts = line.split()
                if len(parts) >= 2:
                    out["vmrss_mib"] = int(parts[1]) / 1024.0
    except OSError:
        pass
    return out


def is_gil_enabled() -> bool:
    fn = getattr(sys, "_is_gil_enabled", None)
    if callable(fn):
        return bool(fn())
    return True


def jit_status() -> Dict[str, Optional[bool]]:
    jit_mod = getattr(sys, "_jit", None)
    if jit_mod is None:
        return {"available": None, "enabled": None, "active": None}
    out: Dict[str, Optional[bool]] = {}
    for key, attr in (
        ("available", "is_available"),
        ("enabled", "is_enabled"),
        ("active", "is_active"),
    ):
        fn = getattr(jit_mod, attr, None)
        out[key] = bool(fn()) if callable(fn) else None
    return out


def median_f(values: Sequence[float]) -> float:
    return float(statistics.median(values))


def quantile_f(values: Sequence[float], q: float) -> float:
    s = sorted(values)
    if not s:
        return 0.0
    idx = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return float(s[idx])


def make_synthetic_batch(batch: int, seq_len: int, vocab_size: int) -> Tuple[Any, Any]:
    """Deterministic batch matching `benchmarks/bench_python_overhead.py`."""
    import numpy as np

    t = batch * seq_len
    tokens = ((np.arange(t, dtype=np.uint64) * 2654435761) % vocab_size).astype(np.uint32)
    targets = ((tokens.astype(np.uint64) + 1) % vocab_size).astype(np.uint32)
    return tokens.reshape(batch, seq_len), targets.reshape(batch, seq_len)


def get_mem_info(ctx: Any) -> Tuple[int, int]:
    """Return `(free_bytes, total_bytes)` from `ctx.mem_info()`."""
    free_b, total_b = ctx.mem_info()
    return int(free_b), int(total_b)


def get_engine_memory_stats(eng: Any) -> Dict[str, int]:
    """Extract VRAM and host memory stats from `eng.memory_stats` (property or callable)."""
    if hasattr(eng, "memory_stats"):
        raw = eng.memory_stats
        ms = raw() if callable(raw) else raw
        vram = ms.vram
        return {
            "region1_weights_bytes": int(vram.region1_weights_bytes),
            "region1_grad_bytes": int(vram.region1_grad_bytes),
            "region1_opt_bytes": int(vram.region1_opt_bytes),
            "region2_saved_bytes": int(vram.region2_saved_bytes),
            "region3_transient_bytes": int(vram.region3_transient_bytes),
            "total_vram_bytes": int(vram.total_vram_bytes),
            "host_opt_bytes": int(ms.host_opt_bytes),
            "host_staging_bytes": int(ms.host_staging_bytes),
            "total_host_bytes": int(ms.total_host_bytes),
        }
    raw_v = eng.vram_stats
    vram = raw_v() if callable(raw_v) else raw_v
    return {
        "region1_weights_bytes": int(vram.region1_weights_bytes),
        "region1_grad_bytes": int(vram.region1_grad_bytes),
        "region1_opt_bytes": int(vram.region1_opt_bytes),
        "region2_saved_bytes": int(vram.region2_saved_bytes),
        "region3_transient_bytes": int(vram.region3_transient_bytes),
        "total_vram_bytes": int(vram.total_vram_bytes),
        "host_opt_bytes": 0,
        "host_staging_bytes": 0,
        "total_host_bytes": 0,
    }


# ---------------------------------------------------------------------------
# Pure-Python BPE-like tokenizer + sequence packer (private per-worker state)
# ---------------------------------------------------------------------------

_VOCAB_WORDS: Tuple[str, ...] = (
    "transformer", "attention", "gradient", "checkpoint", "quantized", "optimizer",
    "streaming", "allocation", "activation", "backward", "forward", "residual",
    "embedding", "projection", "normalization", "sequence", "tokenization",
    "microbatch", "Throughput", "register", "occupancy", "schedule", "pipeline",
    "offload", "pinned", "latency", "overhead", "dispatch", "memory", "kernel",
    "matrix", "multiply", "accumulate", "stochastic", "rounding", "softmax",
    "entropy", "perplexity", "context", "window", "tensor", "stride", "buffer",
    "compute", "synchronize", "parallel", "worker", "collation", "dataset",
    "document", "pretraining", "filtering", "deduplication", "compression",
    "numerical", "stability", "precision", "quantize", "dequantize", "scaling",
    "learning", "momentum", "variance", "decay", "warmup", "cosine", "schedule",
    "implementation", "benchmark", "runtime", "interpreter", "threading",
    "performance", "architecture", "instruction", "bandwidth", "coalesced",
    "shared", "scratchpad", "persistent", "transient", "rematerialization",
    "execution", "compilation", "optimization", "verification", "deterministic",
)

_PUNCT_TOKENS: Tuple[str, ...] = (", ", ". ", ": ", "; ", " = ", " -> ", " + ", " / ", "\n")


def _build_private_merge_ranks() -> Dict[Tuple[int, int], int]:
    """Build a worker-private byte-pair merge table (rank -> merged token id).

    Lower rank means higher merge priority, matching standard BPE encoding.
    """
    ranks: Dict[Tuple[int, int], int] = {}
    next_id = 256

    # Common ASCII English/code bigrams (byte + byte)
    common_bigrams = [
        "th", "he", "in", "er", "an", "re", "on", "at", "en", "nd", "ti", "es",
        "or", "te", "of", "ed", "is", "it", "al", "ar", "st", "to", "nt", "ng",
        "se", "ha", "as", "ou", "io", "le", "ve", "co", "me", "de", "hi", "ri",
        "ro", "ic", "ne", "ea", "ra", "ce", "li", "ch", "ll", "be", "ma", "si",
        "om", "ur", "ca", "el", "ta", "la", "ns", "di", "fo", "ho", "pe", "ec",
        "pr", "no", "ct", "us", "ac", "ot", "il", "tr", "ly", "nc", "et", "ut",
        "ss", "so", "rs", "un", "lo", "wa", "ge", "ie", "wh", "ee", "wi", "em",
        "ad", "ol", "rt", "po", "we", "na", "ul", "ni", "ts", "mo", "ow", "pa",
        "im", "mi", "ai", "sh", "ir", "su", "id", "os", "iv", "ia", "am", "fi",
        "ci", "vi", "pl", "ig", "tu", "ev", "ld", "ry", "mp", "fe", "bl", "ab",
        "gh", "ty", "op", "wo", "sa", "ay", "ex", "ke", "fr", "oo", "av", "ag",
        "if", "ap", "gr", "od", "bo", "sp", "rd", "do", "uc", "bu", "ei", "ov",
        "by", "rm", "ep", "tt", "oc", "fa", "ef", "cu", "rn", "sc", "gi", "da",
        "yo", "cr", "cl", "du", "ga", "qu", "ue", "ck", "ff", "pp", "mm", "nn",
        "00", "10", "32", "64", "12", "24", "48", "96", "->", "==", ", ", ". ",
        ": ", "; ", "  ", " t", " a", " i", " s", " o", " c", " m", " p", " d",
        " b", " f", " w", " r", " n", " e", " l", " g", " h", " k", " q", " v",
    ]
    for bg in common_bigrams:
        b = bg.encode("utf-8")
        pair = (b[0], b[1])
        if pair not in ranks:
            ranks[pair] = next_id
            next_id += 1

    # Higher-order multi-byte subword merges (merged_id + byte, byte + merged_id, merged + merged)
    # Deterministically expand from the bigram IDs so words undergo 3-6 merge passes.
    bigram_ids = list(ranks.values())
    common_suffix_bytes = [ord(c) for c in "ernstiaolcdumgpy "]
    for tid in bigram_ids[:120]:
        for ch in common_suffix_bytes[:6]:
            pair = (tid, ch)
            if pair not in ranks:
                ranks[pair] = next_id
                next_id += 1
    for i in range(0, min(140, len(bigram_ids) - 1), 2):
        pair = (bigram_ids[i], bigram_ids[i + 1])
        if pair not in ranks:
            ranks[pair] = next_id
            next_id += 1
    for i in range(0, min(100, len(bigram_ids) - 3)):
        pair = (bigram_ids[i], bigram_ids[i + 3])
        if pair not in ranks:
            ranks[pair] = next_id
            next_id += 1

    return ranks


def _build_private_corpus(worker_id: int, num_docs: int = 192) -> List[str]:
    """Generate worker-private deterministic text documents (zero shared state)."""
    rng = random.Random(20260101 + worker_id * 104729)
    n_words = len(_VOCAB_WORDS)
    n_punct = len(_PUNCT_TOKENS)
    docs: List[str] = []
    for d in range(num_docs):
        parts: List[str] = []
        word_count = 64 + (d % 32)
        for w in range(word_count):
            word = _VOCAB_WORDS[rng.randrange(n_words)]
            if (w & 7) == 0:
                word = word + str((d * 31 + w * 17) % 1024)
            parts.append(word)
            if (w % 9) == 8:
                parts.append(_PUNCT_TOKENS[rng.randrange(n_punct)])
            else:
                parts.append(" ")
        docs.append("".join(parts))
    return docs


def _pretokenize_piece_bytes(text: str) -> List[List[int]]:
    """Pure-Python whitespace/punctuation pre-tokenizer producing byte-ID lists."""
    pieces: List[List[int]] = []
    raw = text.encode("utf-8")
    cur: List[int] = []
    for b in raw:
        # Split on whitespace (space=32, tab=9, newline=10) or punctuation runs
        if b == 32 or b == 10 or b == 9:
            if cur:
                pieces.append(cur)
                cur = []
            cur.append(b)
        elif (48 <= b <= 57) or (65 <= b <= 90) or (97 <= b <= 122) or b == 95:
            # Lowercase ASCII letters during normalization
            if 65 <= b <= 90:
                b += 32
            cur.append(b)
        else:
            if cur:
                pieces.append(cur)
                cur = []
            pieces.append([b])
    if cur:
        pieces.append(cur)
    return pieces


def _bpe_encode_piece(ids: List[int], ranks: Dict[Tuple[int, int], int]) -> List[int]:
    """Greedy pure-Python byte-pair merge loop over a single pre-tokenized piece."""
    n = len(ids)
    if n < 2:
        return ids
    work = ids
    ranks_get = ranks.get
    while len(work) >= 2:
        best_rank = 1 << 30
        best_pos = -1
        best_new = -1
        limit = len(work) - 1
        i = 0
        while i < limit:
            merged = ranks_get((work[i], work[i + 1]))
            if merged is not None and merged < best_rank:
                best_rank = merged
                best_pos = i
                best_new = merged
            i += 1
        if best_pos < 0:
            break
        # Merge all non-overlapping occurrences of the winning pair
        p0 = work[best_pos]
        p1 = work[best_pos + 1]
        nxt: List[int] = []
        j = 0
        m = len(work)
        while j < m:
            if j + 1 < m and work[j] == p0 and work[j + 1] == p1:
                nxt.append(best_new)
                j += 2
            else:
                nxt.append(work[j])
                j += 1
        work = nxt
    return work


def _doc_ngram_uniqueness(tokens: List[int]) -> float:
    """Compute 4-gram uniqueness ratio in pure Python (simulates dedup/quality filter)."""
    n = len(tokens)
    if n < 4:
        return 1.0
    seen = set()
    for i in range(n - 3):
        h = (
            (tokens[i] & 0xFFFF)
            | ((tokens[i + 1] & 0xFFFF) << 16)
            | ((tokens[i + 2] & 0xFFFF) << 32)
            | ((tokens[i + 3] & 0xFFFF) << 48)
        )
        seen.add(h)
    return len(seen) / float(n - 3)


class PrivateBpeWorker:
    """Per-thread worker holding completely private corpus + BPE merge tables."""

    def __init__(self, worker_id: int, vocab_size: int) -> None:
        self.worker_id = worker_id
        self.vocab_size = vocab_size
        self.ranks = _build_private_merge_ranks()
        self.docs = _build_private_corpus(worker_id)
        self.eos_id = 1

    def encode_doc(self, doc: str) -> List[int]:
        out: List[int] = []
        vocab_size = self.vocab_size
        ranks = self.ranks
        for piece in _pretokenize_piece_bytes(doc):
            merged = _bpe_encode_piece(piece, ranks)
            for tid in merged:
                out.append(tid % vocab_size)
        return out

    def build_batch(
        self,
        batch_idx: int,
        batch_size: int,
        seq_len: int,
        oversample: int,
    ) -> Tuple[Any, Any]:
        """Tokenize, score/filter, pack, and collate one `(tokens, targets)` batch."""
        import numpy as np

        needed = batch_size * (seq_len + 1)
        target_candidates = needed * max(1, oversample)
        docs = self.docs
        n_docs = len(docs)
        cursor = (batch_idx * 13 + self.worker_id * 37) % n_docs

        scored_docs: List[Tuple[float, List[int]]] = []
        total_toks = 0
        while total_toks < target_candidates:
            toks = self.encode_doc(docs[cursor])
            score = _doc_ngram_uniqueness(toks)
            scored_docs.append((score, toks))
            total_toks += len(toks) + 1
            cursor = (cursor + 1) % n_docs

        # Prefer highest-diversity documents when packing sequences
        scored_docs.sort(key=lambda item: item[0], reverse=True)
        packed: List[int] = []
        eos_id = self.eos_id
        for _, toks in scored_docs:
            packed.extend(toks)
            packed.append(eos_id)
            if len(packed) >= needed:
                break

        arr = np.asarray(packed[:needed], dtype=np.uint32).reshape(batch_size, seq_len + 1)
        tokens = np.ascontiguousarray(arr[:, :-1])
        targets = np.ascontiguousarray(arr[:, 1:])
        return tokens, targets


# ---------------------------------------------------------------------------
# Worker benchmarks
# ---------------------------------------------------------------------------


def bench_ffi_micro(
    ctx: Any,
    xla_mod: Any,
    ffi_iters: int = 10_000,
    ffi_trials: int = 7,
) -> Dict[str, Any]:
    """Benchmark (a.1): FFI dispatch median ns/call (matching bench_python_overhead.py)."""
    arena = xla_mod.VramArena(ctx, 16 * 1024)
    ev = ctx.create_timing_event()
    st = ctx.compute_stream()
    ev_iters = max(200, ffi_iters // 10)

    # Warmup each call path once
    for _ in range(1000):
        _ = ctx.props.sm_count
        _ = arena.used
    for _ in range(100):
        ev.record(st)
    st.synchronize()

    sm_ns_trials: List[float] = []
    used_ns_trials: List[float] = []
    ev_ns_trials: List[float] = []

    for _ in range(ffi_trials):
        t0 = time.perf_counter_ns()
        for _ in range(ffi_iters):
            _ = ctx.props.sm_count
        sm_ns_trials.append((time.perf_counter_ns() - t0) / ffi_iters)

        t0 = time.perf_counter_ns()
        for _ in range(ffi_iters):
            _ = arena.used
        used_ns_trials.append((time.perf_counter_ns() - t0) / ffi_iters)

        t0 = time.perf_counter_ns()
        for _ in range(ev_iters):
            ev.record(st)
        st.synchronize()
        ev_ns_trials.append((time.perf_counter_ns() - t0) / ev_iters)

    del ev
    del arena
    gc.collect()
    ctx.sync_all()

    return {
        "ffi_iters": ffi_iters,
        "event_iters": ev_iters,
        "trials": ffi_trials,
        "ctx_props_sm_count_ns": median_f(sm_ns_trials),
        "arena_used_ns": median_f(used_ns_trials),
        "timing_event_record_ns": median_f(ev_ns_trials),
        "ctx_props_sm_count_trials_ns": [round(x, 2) for x in sm_ns_trials],
        "arena_used_trials_ns": [round(x, 2) for x in used_ns_trials],
        "timing_event_record_trials_ns": [round(x, 2) for x in ev_ns_trials],
    }


def _resolve_optimizer_kind(xla_mod: Any) -> Any:
    opt_kind = getattr(xla_mod, "OptimizerKind", None)
    if opt_kind is None:
        opt_kind = getattr(xla_mod._core, "OptimizerKind")
    return opt_kind


def bench_train_step_overhead(
    ctx: Any,
    xla_mod: Any,
    batch_size: int,
    seq_len: int,
    warmup: int,
    iters: int,
) -> Dict[str, Any]:
    """Benchmark (a.2): 134M `train_step` wall-vs-GPU Python dispatch overhead."""
    OptimizerKind = _resolve_optimizer_kind(xla_mod)
    arch = (
        xla_mod.TargetArch.Sm61
        if ctx.default_arch() == "sm_61"
        else xla_mod.TargetArch.Sm52
    )
    cfg = (
        xla_mod.Transformer4BitConfig.preset_100m_with_policy(
            batch_size, seq_len, xla_mod.RematPolicy.full(), arch
        )
        .with_streaming_optimizer(True)
        .with_optimizer_kind(OptimizerKind.AdamW8Bit)
    )

    gc.collect()
    ctx.sync_all()
    free_before, total_vram = get_mem_info(ctx)

    eng = xla_mod.Transformer4BitEngine(ctx, cfg)
    mem_stats = get_engine_memory_stats(eng)
    free_after_init, _ = get_mem_info(ctx)
    min_free = free_after_init

    st = ctx.compute_stream()
    start_ev = xla_mod.TimingEvent(ctx)
    end_ev = xla_mod.TimingEvent(ctx)
    tokens, targets = make_synthetic_batch(batch_size, seq_len, cfg.vocab_size)

    step = 0
    for _ in range(warmup):
        step += 1
        opt = xla_mod.AdamWParams(
            lr=1e-3, step=step, rng_seed=(step * 0x9E3779B9) & 0xFFFFFFFF
        )
        loss = eng.train_step(tokens, targets, opt)
        if not math.isfinite(loss):
            raise RuntimeError(f"Non-finite warmup loss in bench_train_step_overhead: {loss}")
    st.synchronize()

    gpu_ms_samples: List[float] = []
    wall_ms_samples: List[float] = []
    overhead_us_samples: List[float] = []
    last_loss = 0.0

    for _ in range(iters):
        step += 1
        opt = xla_mod.AdamWParams(
            lr=1e-3, step=step, rng_seed=(step * 0x9E3779B9) & 0xFFFFFFFF
        )
        t0 = time.perf_counter()
        start_ev.record(st)
        loss = eng.train_step(tokens, targets, opt)
        end_ev.record(st)
        end_ev.synchronize()
        wall_ms = (time.perf_counter() - t0) * 1e3
        gpu_ms = float(xla_mod.TimingEvent.elapsed_ms(start_ev, end_ev))
        if not math.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at step {step}: {loss}")
        last_loss = float(loss)
        wall_ms_samples.append(wall_ms)
        gpu_ms_samples.append(gpu_ms)
        overhead_us_samples.append((wall_ms - gpu_ms) * 1e3)
        free_now, _ = get_mem_info(ctx)
        if free_now < min_free:
            min_free = free_now

    del start_ev, end_ev, eng
    gc.collect()
    ctx.sync_all()
    free_after_cleanup, _ = get_mem_info(ctx)

    gpu_ms_med = median_f(gpu_ms_samples)
    wall_ms_med = median_f(wall_ms_samples)
    overhead_us_med = median_f(overhead_us_samples)
    toks_per_step = batch_size * seq_len
    tok_s_gpu = toks_per_step / (gpu_ms_med * 1e-3)
    tok_s_wall = toks_per_step / (wall_ms_med * 1e-3)
    tflops_gpu = float(cfg.estimated_flops_per_step()) / (gpu_ms_med * 1e9)
    vram_delta_bytes = max(0, free_before - min_free)

    return {
        "config": {
            "preset": "134M",
            "batch_size": batch_size,
            "seq_len": seq_len,
            "remat_policy": "full",
            "streaming_optimizer": True,
            "optimizer_kind": "AdamW8Bit",
            "arch": ctx.default_arch(),
            "warmup": warmup,
            "iters": iters,
        },
        "gpu_ms_median": gpu_ms_med,
        "wall_ms_median": wall_ms_med,
        "wall_minus_gpu_us_median": overhead_us_med,
        "wall_minus_gpu_us_from_medians": (wall_ms_med - gpu_ms_med) * 1e3,
        "gpu_ms_p95": quantile_f(gpu_ms_samples, 0.95),
        "wall_ms_p95": quantile_f(wall_ms_samples, 0.95),
        "tok_per_s_gpu": tok_s_gpu,
        "tok_per_s_wall": tok_s_wall,
        "estimated_tflops_gpu": tflops_gpu,
        "last_loss": last_loss,
        "memory_stats": mem_stats,
        "vram_reported_mib": mem_stats["total_vram_bytes"] / MIB,
        "vram_cuda_delta_bytes": vram_delta_bytes,
        "vram_cuda_delta_mib": vram_delta_bytes / MIB,
        "vram_total_mib": total_vram / MIB,
        "vram_post_cleanup_delta_mib": max(0, free_before - free_after_cleanup) / MIB,
    }


def bench_standalone_pipeline(
    vocab_size: int,
    batch_size: int,
    seq_len: int,
    threads: int,
    num_batches: int,
    oversample: int,
) -> Dict[str, Any]:
    """Benchmark (b.1): Standalone 4-thread pure-Python BPE tokenization + collation."""
    job_q: "queue.Queue[Optional[int]]" = queue.Queue()
    batch_q: "queue.Queue[Tuple[int, Any, Any]]" = queue.Queue(maxsize=max(4, threads * 2))
    ready = threading.Barrier(threads + 1)
    errors: List[BaseException] = []

    def worker_fn(wid: int) -> None:
        try:
            worker = PrivateBpeWorker(wid, vocab_size)
            # Warm up 1 batch per worker before barrier (warms JIT/caches)
            _ = worker.build_batch(0, batch_size, seq_len, oversample)
            ready.wait()
            while True:
                idx = job_q.get()
                if idx is None:
                    return
                toks, tgts = worker.build_batch(idx, batch_size, seq_len, oversample)
                batch_q.put((idx, toks, tgts))
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)
            try:
                ready.abort()
            except Exception:
                pass
            raise

    with concurrent.futures.ThreadPoolExecutor(max_workers=threads) as pool:
        futs = [pool.submit(worker_fn, wid) for wid in range(threads)]
        ready.wait()

        t0 = time.perf_counter()
        for b in range(num_batches):
            job_q.put(b + 1)
        for _ in range(threads):
            job_q.put(None)

        checksum = 0
        for _ in range(num_batches):
            _, toks, tgts = batch_q.get()
            if toks.shape != (batch_size, seq_len) or tgts.shape != (batch_size, seq_len):
                raise RuntimeError(f"Unexpected collated batch shape: {toks.shape}, {tgts.shape}")
            checksum ^= int(toks[0, 0]) ^ int(tgts[-1, -1])
        elapsed_s = time.perf_counter() - t0

        for f in futs:
            f.result()

    if errors:
        raise errors[0]

    batches_per_s = num_batches / elapsed_s
    ms_per_batch = (elapsed_s * 1e3) / num_batches
    toks_per_s = (num_batches * batch_size * seq_len) / elapsed_s
    return {
        "threads": threads,
        "num_batches": num_batches,
        "oversample": oversample,
        "elapsed_s": elapsed_s,
        "batches_per_s": batches_per_s,
        "ms_per_batch": ms_per_batch,
        "tokens_per_s": toks_per_s,
        "checksum": checksum,
    }


def bench_overlapped_training(
    ctx: Any,
    xla_mod: Any,
    optimizer_name: str,
    optimizer_kind: Any,
    batch_size: int,
    seq_len: int,
    threads: int,
    warmup: int,
    iters: int,
    oversample: int,
) -> Dict[str, Any]:
    """Benchmark (b.2): 4-thread BPE producer bounded-queue overlapped with GPU `train_step`."""
    arch = (
        xla_mod.TargetArch.Sm61
        if ctx.default_arch() == "sm_61"
        else xla_mod.TargetArch.Sm52
    )
    cfg = (
        xla_mod.Transformer4BitConfig.preset_100m_with_policy(
            batch_size, seq_len, xla_mod.RematPolicy.full(), arch
        )
        .with_streaming_optimizer(True)
        .with_optimizer_kind(optimizer_kind)
    )

    gc.collect()
    ctx.sync_all()
    free_before, _ = get_mem_info(ctx)

    eng = xla_mod.Transformer4BitEngine(ctx, cfg)
    mem_stats = get_engine_memory_stats(eng)
    free_after_init, _ = get_mem_info(ctx)
    min_free = free_after_init

    st = ctx.compute_stream()
    start_ev = xla_mod.TimingEvent(ctx)
    end_ev = xla_mod.TimingEvent(ctx)

    total_steps = warmup + iters
    job_q: "queue.Queue[Optional[int]]" = queue.Queue()
    batch_q: "queue.Queue[Tuple[int, Any, Any]]" = queue.Queue(maxsize=4)
    ready = threading.Barrier(threads + 1)
    stop_event = threading.Event()
    worker_errors: List[BaseException] = []

    def producer(wid: int) -> None:
        try:
            worker = PrivateBpeWorker(wid, cfg.vocab_size)
            _ = worker.build_batch(0, batch_size, seq_len, oversample)
            ready.wait()
            while not stop_event.is_set():
                idx = job_q.get()
                if idx is None:
                    return
                toks, tgts = worker.build_batch(idx, batch_size, seq_len, oversample)
                while not stop_event.is_set():
                    try:
                        batch_q.put((idx, toks, tgts), timeout=0.05)
                        break
                    except queue.Full:
                        continue
        except BaseException as exc:  # pragma: no cover
            worker_errors.append(exc)
            stop_event.set()
            try:
                ready.abort()
            except Exception:
                pass
            raise

    step_wall_ms_samples: List[float] = []
    gpu_ms_samples: List[float] = []
    queue_wait_ms_samples: List[float] = []
    last_loss = 0.0

    with concurrent.futures.ThreadPoolExecutor(max_workers=threads) as pool:
        futs = [pool.submit(producer, wid) for wid in range(threads)]
        ready.wait()

        # Enqueue exact number of batches needed (bounded batch_q throttles producers)
        for s in range(1, total_steps + 1):
            job_q.put(s)
        for _ in range(threads):
            job_q.put(None)

        try:
            # Warmup steps (pulls from live bounded queue to reach steady state)
            step = 0
            for _ in range(warmup):
                step += 1
                _, toks, tgts = batch_q.get()
                opt = xla_mod.AdamWParams(
                    lr=1e-3, step=step, rng_seed=(step * 0x9E3779B9) & 0xFFFFFFFF
                )
                loss = eng.train_step(toks, tgts, opt)
                if not math.isfinite(loss):
                    raise RuntimeError(f"Non-finite warmup loss ({optimizer_name}): {loss}")
            st.synchronize()

            loop_t0 = time.perf_counter()
            for _ in range(iters):
                step += 1
                t_step0 = time.perf_counter()
                _, toks, tgts = batch_q.get()
                q_wait_ms = (time.perf_counter() - t_step0) * 1e3

                opt = xla_mod.AdamWParams(
                    lr=1e-3, step=step, rng_seed=(step * 0x9E3779B9) & 0xFFFFFFFF
                )
                start_ev.record(st)
                loss = eng.train_step(toks, tgts, opt)
                end_ev.record(st)
                end_ev.synchronize()

                step_wall_ms = (time.perf_counter() - t_step0) * 1e3
                gpu_ms = float(xla_mod.TimingEvent.elapsed_ms(start_ev, end_ev))
                if not math.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss ({optimizer_name}) at step {step}: {loss}")
                last_loss = float(loss)
                step_wall_ms_samples.append(step_wall_ms)
                gpu_ms_samples.append(gpu_ms)
                queue_wait_ms_samples.append(q_wait_ms)
                free_now, _ = get_mem_info(ctx)
                if free_now < min_free:
                    min_free = free_now
            loop_elapsed_s = time.perf_counter() - loop_t0
        finally:
            stop_event.set()
            # Drain queue in case a producer is blocked on put
            while True:
                try:
                    batch_q.get_nowait()
                except queue.Empty:
                    break
            for f in futs:
                f.result()

    if worker_errors:
        raise worker_errors[0]

    del start_ev, end_ev, eng
    gc.collect()
    ctx.sync_all()
    free_after_cleanup, _ = get_mem_info(ctx)

    toks_per_step = batch_size * seq_len
    loop_ms_per_step = (loop_elapsed_s * 1e3) / iters
    loop_tok_per_s = (iters * toks_per_step) / loop_elapsed_s
    step_wall_med = median_f(step_wall_ms_samples)
    gpu_med = median_f(gpu_ms_samples)
    q_wait_med = median_f(queue_wait_ms_samples)
    vram_delta_bytes = max(0, free_before - min_free)

    return {
        "optimizer_kind": optimizer_name,
        "threads": threads,
        "queue_maxsize": 4,
        "oversample": oversample,
        "warmup": warmup,
        "iters": iters,
        "loop_elapsed_s": loop_elapsed_s,
        "ms_per_step": loop_ms_per_step,
        "tok_per_s": loop_tok_per_s,
        "step_wall_ms_median": step_wall_med,
        "gpu_ms_median": gpu_med,
        "queue_wait_ms_median": q_wait_med,
        "queue_wait_ms_p95": quantile_f(queue_wait_ms_samples, 0.95),
        "last_loss": last_loss,
        "memory_stats": mem_stats,
        "vram_reported_mib": mem_stats["total_vram_bytes"] / MIB,
        "vram_cuda_delta_bytes": vram_delta_bytes,
        "vram_cuda_delta_mib": vram_delta_bytes / MIB,
        "host_opt_mib": mem_stats["host_opt_bytes"] / MIB,
        "host_staging_mib": mem_stats["host_staging_bytes"] / MIB,
        "total_host_mib": mem_stats["total_host_bytes"] / MIB,
        "vram_post_cleanup_delta_mib": max(0, free_before - free_after_cleanup) / MIB,
    }


def run_worker(args: argparse.Namespace) -> int:
    """Execute all benchmarks inside the active target Python interpreter."""
    proc_before = read_proc_status_mib()
    gil_before = is_gil_enabled()

    # Fallback to --python-repo/python ONLY when xla1080 is not already resolvable
    if importlib.util.find_spec("xla1080") is None and args.python_repo:
        repo_py = Path(args.python_repo) / "python"
        if repo_py.is_dir():
            sys.path.append(str(repo_py))

    import numpy as np
    import xla1080
    import xla1080._core as xla_core

    gil_after = is_gil_enabled()
    ctx = xla1080.DeviceContext(args.device)
    free_init, total_vram = get_mem_info(ctx)
    proc_after_init = read_proc_status_mib()

    t_start = time.perf_counter()

    # (a) FFI microbenchmark + 134M train_step wall-vs-GPU overhead
    ffi_res = bench_ffi_micro(
        ctx, xla1080, ffi_iters=args.ffi_iters, ffi_trials=args.ffi_trials
    )
    train_res = bench_train_step_overhead(
        ctx,
        xla1080,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        warmup=args.warmup,
        iters=args.iters,
    )

    # (b) Multi-threaded Python batch tokenization/collation (standalone + overlapped)
    vocab_size = 32000
    standalone_res = bench_standalone_pipeline(
        vocab_size=vocab_size,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        threads=args.threads,
        num_batches=args.standalone_batches,
        oversample=args.oversample,
    )

    OptimizerKind = _resolve_optimizer_kind(xla1080)
    overlapped_8bit = bench_overlapped_training(
        ctx,
        xla1080,
        optimizer_name="AdamW8Bit",
        optimizer_kind=OptimizerKind.AdamW8Bit,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        threads=args.threads,
        warmup=args.warmup,
        iters=args.iters,
        oversample=args.oversample,
    )
    overlapped_offload = bench_overlapped_training(
        ctx,
        xla1080,
        optimizer_name="AdamW8BitCpuOffload",
        optimizer_kind=OptimizerKind.AdamW8BitCpuOffload,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        threads=args.threads,
        warmup=args.warmup,
        iters=args.iters,
        oversample=args.oversample,
    )

    gc.collect()
    ctx.sync_all()
    free_end, _ = get_mem_info(ctx)
    proc_after = read_proc_status_mib()
    total_elapsed_s = time.perf_counter() - t_start

    peak_reported_vram_bytes = max(
        train_res["memory_stats"]["total_vram_bytes"],
        overlapped_8bit["memory_stats"]["total_vram_bytes"],
        overlapped_offload["memory_stats"]["total_vram_bytes"],
    )
    peak_cuda_vram_delta_mib = max(
        train_res["vram_cuda_delta_mib"],
        overlapped_8bit["vram_cuda_delta_mib"],
        overlapped_offload["vram_cuda_delta_mib"],
    )

    vmhwm_before = proc_before["vmhwm_mib"]
    vmhwm_after = proc_after["vmhwm_mib"]
    vmhwm_delta = (
        (vmhwm_after - vmhwm_before)
        if (vmhwm_before is not None and vmhwm_after is not None)
        else None
    )

    payload: Dict[str, Any] = {
        "schema_version": 1,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "label": args.label,
        "status": "OK",
        "elapsed_s": total_elapsed_s,
        "interpreter": {
            "executable": sys.executable,
            "sys_version": sys.version,
            "version_info": list(sys.version_info[:3]),
            "gil_enabled_before_import": gil_before,
            "gil_enabled_after_import": gil_after,
            "gil_enabled": gil_after,
            "python_jit_env": os.environ.get("PYTHON_JIT"),
            "jit_status": jit_status(),
            "pythonmalloc_env": os.environ.get("PYTHONMALLOC"),
            "numpy_version": np.__version__,
            "xla1080_loaded": True,
            "xla1080_version": getattr(xla1080, "__version__", None),
            "xla1080_file": getattr(xla1080, "__file__", None),
            "xla1080_core_file": getattr(xla_core, "__file__", None),
        },
        "device": {
            "ordinal": args.device,
            "name": ctx.props.name,
            "target_arch": ctx.props.target_arch,
            "default_arch": ctx.default_arch(),
            "sm_count": int(ctx.props.sm_count),
            "total_vram_bytes": total_vram,
            "total_vram_mib": total_vram / MIB,
        },
        "bench_a_ffi": ffi_res,
        "bench_a_train_step": train_res,
        "bench_b_pipeline": {
            "standalone": standalone_res,
            "overlapped_adamw8bit": overlapped_8bit,
            "overlapped_adamw8bit_offload": overlapped_offload,
        },
        "bench_c_memory": {
            "vram_free_init_mib": free_init / MIB,
            "vram_free_end_mib": free_end / MIB,
            "peak_reported_vram_bytes": peak_reported_vram_bytes,
            "peak_reported_vram_mib": peak_reported_vram_bytes / MIB,
            "peak_cuda_vram_delta_mib": peak_cuda_vram_delta_mib,
            "adamw8bit_reported_vram_mib": overlapped_8bit["vram_reported_mib"],
            "adamw8bit_cuda_vram_delta_mib": overlapped_8bit["vram_cuda_delta_mib"],
            "offload_reported_vram_mib": overlapped_offload["vram_reported_mib"],
            "offload_cuda_vram_delta_mib": overlapped_offload["vram_cuda_delta_mib"],
            "offload_total_host_mib": overlapped_offload["total_host_mib"],
            "vmhwm_before_mib": vmhwm_before,
            "vmhwm_after_init_mib": proc_after_init["vmhwm_mib"],
            "vmhwm_after_mib": vmhwm_after,
            "vmhwm_delta_mib": vmhwm_delta,
            "vmrss_before_mib": proc_before["vmrss_mib"],
            "vmrss_after_mib": proc_after["vmrss_mib"],
        },
    }

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    # Compact one-block summary on stdout
    print(
        f"[{args.label}] OK | gil={gil_after} | "
        f"FFI(ns): sm={ffi_res['ctx_props_sm_count_ns']:.1f} "
        f"used={ffi_res['arena_used_ns']:.1f} ev={ffi_res['timing_event_record_ns']:.1f} | "
        f"134M: gpu={train_res['gpu_ms_median']:.2f}ms "
        f"wall-gpu={train_res['wall_minus_gpu_us_median']:.1f}us "
        f"{train_res['tok_per_s_wall']:.1f} tok/s | "
        f"HostTok: {standalone_res['batches_per_s']:.2f} b/s ({standalone_res['ms_per_batch']:.1f}ms/b) | "
        f"Overlap8b: {overlapped_8bit['tok_per_s']:.1f} tok/s (qwait={overlapped_8bit['queue_wait_ms_median']:.1f}ms) | "
        f"Offload8b: {overlapped_offload['tok_per_s']:.1f} tok/s (qwait={overlapped_offload['queue_wait_ms_median']:.1f}ms) | "
        f"VRAM: rep={peak_reported_vram_bytes / MIB:.2f}MiB cuda_d={peak_cuda_vram_delta_mib:.2f}MiB | "
        f"VmHWM: {vmhwm_before or 0.0:.1f}->{vmhwm_after or 0.0:.1f}MiB"
    )
    return 0


# ---------------------------------------------------------------------------
# Driver mode: wheel selection, serial orchestration, Adoption Gate, Markdown
# ---------------------------------------------------------------------------


def find_matching_wheel(wheel_dir: Path, wheel_tag: str) -> Optional[Path]:
    """Find the newest `.whl` in `wheel_dir` matching `cp314`, `cp315`, or `cp315t`."""
    if not wheel_dir.is_dir():
        return None
    candidates: List[Path] = []
    for whl in sorted(wheel_dir.glob("*.whl")):
        name = whl.name.lower()
        if not name.startswith("xla1080"):
            continue
        if wheel_tag == "cp315t":
            if "cp315t" in name:
                candidates.append(whl)
        elif wheel_tag == "cp315":
            if "cp315-" in name and "cp315t" not in name:
                candidates.append(whl)
        elif wheel_tag == "cp314":
            if "cp314-" in name and "cp314t" not in name:
                candidates.append(whl)
    if not candidates:
        return None
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def build_worker_env(
    spec: RuntimeSpec,
    wheel_extract_dir: Optional[Path],
) -> Dict[str, str]:
    """Build a clean subprocess environment without leaked JIT/MALLOC switches."""
    env = os.environ.copy()
    # Prevent host shell from contaminating controlled experiments
    for key in ("PYTHON_JIT", "PYTHONMALLOC", "PYTHON_GIL"):
        env.pop(key, None)
    for key, val in spec.env_vars:
        env[key] = val
    if wheel_extract_dir is not None:
        existing = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = (
            f"{wheel_extract_dir}{os.pathsep}{existing}"
            if existing
            else str(wheel_extract_dir)
        )
    return env


def run_single_runtime(
    spec: RuntimeSpec,
    script_path: Path,
    envs_dir: Path,
    wheel_dir: Optional[Path],
    python_repo: Optional[Path],
    args: argparse.Namespace,
) -> Dict[str, Any]:
    """Run one runtime worker subprocess serially and parse its JSON report."""
    py_exe = envs_dir / spec.env_name / "bin" / "python"
    if not py_exe.exists():
        return {
            "label": spec.label,
            "status": "FAIL",
            "error": f"Interpreter not found: {py_exe}",
            "exit_code": -1,
            "wheel_used": None,
        }

    with tempfile.TemporaryDirectory(prefix=f"xla1080_bench_{spec.label}_") as tmp_s:
        tmp_dir = Path(tmp_s)
        json_out = tmp_dir / f"{spec.label}.json"
        wheel_used: Optional[str] = None
        extract_dir: Optional[Path] = None

        if wheel_dir is not None:
            whl = find_matching_wheel(wheel_dir, spec.wheel_tag)
            if whl is not None:
                extract_dir = tmp_dir / "site"
                extract_dir.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(whl, "r") as zf:
                    zf.extractall(extract_dir)
                wheel_used = str(whl)

        env = build_worker_env(spec, extract_dir)
        cmd: List[str] = [
            str(py_exe),
            str(script_path),
            "--worker",
            "--label",
            spec.label,
            "--iters",
            str(args.iters),
            "--warmup",
            str(args.warmup),
            "--batch-size",
            str(args.batch_size),
            "--seq-len",
            str(args.seq_len),
            "--threads",
            str(args.threads),
            "--ffi-iters",
            str(args.ffi_iters),
            "--ffi-trials",
            str(args.ffi_trials),
            "--standalone-batches",
            str(args.standalone_batches),
            "--oversample",
            str(args.oversample),
            "--device",
            str(args.device),
            "--json-out",
            str(json_out),
        ]
        if python_repo is not None:
            cmd.extend(["--python-repo", str(python_repo)])

        print(f"==> Running {spec.label} ({spec.description}) ...", flush=True)
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                cmd,
                env=env,
                capture_output=True,
                text=True,
                timeout=args.timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            return {
                "label": spec.label,
                "status": "FAIL",
                "error": f"Timed out after {args.timeout}s",
                "exit_code": -2,
                "wheel_used": wheel_used,
                "stderr_tail": (exc.stderr or "")[-1000:] if isinstance(exc.stderr, str) else "",
            }
        wall_s = time.perf_counter() - t0

        if proc.stdout.strip():
            print("    " + proc.stdout.strip().replace("\n", "\n    "), flush=True)

        if proc.returncode != 0 or not json_out.exists():
            err_tail = (proc.stderr or "").strip()[-1500:]
            if err_tail:
                print(f"    [stderr] {err_tail}", file=sys.stderr, flush=True)
            return {
                "label": spec.label,
                "status": "FAIL",
                "error": f"Worker exited with code {proc.returncode}",
                "exit_code": proc.returncode,
                "driver_wall_s": wall_s,
                "wheel_used": wheel_used,
                "stdout_tail": (proc.stdout or "").strip()[-1000:],
                "stderr_tail": err_tail,
            }

        data: Dict[str, Any] = json.loads(json_out.read_text(encoding="utf-8"))
        data["exit_code"] = proc.returncode
        data["driver_wall_s"] = wall_s
        data["wheel_used"] = wheel_used

        # Explicit free-threaded verification for cp315t
        if spec.expect_gil_disabled:
            gil_after = data.get("interpreter", {}).get("gil_enabled_after_import", True)
            data["gil_disabled_verified"] = (gil_after is False)
            if gil_after is not False:
                print(
                    f"    [WARNING] {spec.label}: sys._is_gil_enabled() returned {gil_after!r} "
                    f"after importing xla1080 (extension may lack gil_used=false)!",
                    file=sys.stderr,
                    flush=True,
                )
        else:
            data["gil_disabled_verified"] = None
        return data


def evaluate_adoption_gate(
    results: Dict[str, Dict[str, Any]],
    order: Sequence[str],
) -> Dict[str, Dict[str, Any]]:
    """Evaluate the Adoption Gate for each runtime against the `cp314` baseline."""
    base = results.get("cp314")
    base_ok = bool(base and base.get("status") == "OK" and base.get("exit_code", 1) == 0)

    gates: Dict[str, Dict[str, Any]] = {}
    for label in order:
        res = results[label]
        spec = RUNTIME_BY_LABEL[label]
        worker_ok = (
            res.get("status") == "OK"
            and res.get("exit_code", 1) == 0
            and res.get("interpreter", {}).get("xla1080_loaded") is True
        )
        if spec.expect_gil_disabled and res.get("gil_disabled_verified") is not True:
            worker_ok = False

        if label == "cp314":
            gates[label] = {
                "verdict": "BASELINE" if worker_ok else "FAIL",
                "worker_ok": worker_ok,
                "reasons": [] if worker_ok else [res.get("error", "baseline worker failed")],
                "host_pipeline_gain_pct": 0.0 if worker_ok else None,
                "overlapped_8bit_gain_pct": 0.0 if worker_ok else None,
                "overlapped_offload_gain_pct": 0.0 if worker_ok else None,
                "best_gain_pct": 0.0 if worker_ok else None,
                "vram_reported_diff_mib": 0.0 if worker_ok else None,
                "vram_cuda_diff_mib": 0.0 if worker_ok else None,
                "vram_regression_mib": 0.0 if worker_ok else None,
                "rss_delta_mib": 0.0 if worker_ok else None,
            }
            continue

        if not worker_ok:
            reasons: List[str] = []
            if res.get("status") != "OK":
                reasons.append(res.get("error", "worker_failed"))
            if spec.expect_gil_disabled and res.get("gil_disabled_verified") is not True:
                reasons.append("gil_enabled_in_free_threaded")
            gates[label] = {
                "verdict": "FAIL",
                "worker_ok": False,
                "reasons": reasons or ["worker_failed"],
                "host_pipeline_gain_pct": None,
                "overlapped_8bit_gain_pct": None,
                "overlapped_offload_gain_pct": None,
                "best_gain_pct": None,
                "vram_reported_diff_mib": None,
                "vram_cuda_diff_mib": None,
                "vram_regression_mib": None,
                "rss_delta_mib": None,
            }
            continue

        if not base_ok or base is None:
            gates[label] = {
                "verdict": "NO_BASELINE",
                "worker_ok": True,
                "reasons": ["cp314_baseline_unavailable"],
                "host_pipeline_gain_pct": None,
                "overlapped_8bit_gain_pct": None,
                "overlapped_offload_gain_pct": None,
                "best_gain_pct": None,
                "vram_reported_diff_mib": None,
                "vram_cuda_diff_mib": None,
                "vram_regression_mib": None,
                "rss_delta_mib": None,
            }
            continue

        b_pipe = base["bench_b_pipeline"]
        r_pipe = res["bench_b_pipeline"]
        host_gain = (
            (r_pipe["standalone"]["batches_per_s"] / b_pipe["standalone"]["batches_per_s"]) - 1.0
        ) * 100.0
        ov8_gain = (
            (r_pipe["overlapped_adamw8bit"]["tok_per_s"] / b_pipe["overlapped_adamw8bit"]["tok_per_s"])
            - 1.0
        ) * 100.0
        ov_off_gain = (
            (
                r_pipe["overlapped_adamw8bit_offload"]["tok_per_s"]
                / b_pipe["overlapped_adamw8bit_offload"]["tok_per_s"]
            )
            - 1.0
        ) * 100.0
        best_gain = max(host_gain, ov8_gain, ov_off_gain)

        b_mem = base["bench_c_memory"]
        r_mem = res["bench_c_memory"]
        vram_rep_diff = r_mem["peak_reported_vram_mib"] - b_mem["peak_reported_vram_mib"]
        vram_cuda_diff = r_mem["peak_cuda_vram_delta_mib"] - b_mem["peak_cuda_vram_delta_mib"]
        vram_regression = max(vram_rep_diff, vram_cuda_diff)

        b_rss = b_mem.get("vmhwm_after_mib")
        r_rss = r_mem.get("vmhwm_after_mib")
        rss_delta = (r_rss - b_rss) if (b_rss is not None and r_rss is not None) else None

        reasons = []
        gain_ok = best_gain > GATE_MIN_GAIN_PCT
        if not gain_ok:
            reasons.append(f"gain={best_gain:+.1f}%<=+{GATE_MIN_GAIN_PCT:.0f}%")

        vram_ok = vram_regression <= GATE_MAX_VRAM_REGRESSION_MIB
        if not vram_ok:
            reasons.append(
                f"vram_reg=+{vram_regression:.2f}MiB>{GATE_MAX_VRAM_REGRESSION_MIB:.1f}MiB"
            )

        rss_ok = rss_delta is not None and rss_delta < GATE_MAX_EXTRA_RSS_MIB
        if rss_delta is None:
            reasons.append("rss_unavailable")
        elif not rss_ok:
            reasons.append(f"rss_delta=+{rss_delta:.1f}MiB>={GATE_MAX_EXTRA_RSS_MIB:.0f}MiB")

        passed = worker_ok and gain_ok and vram_ok and rss_ok
        gates[label] = {
            "verdict": "PASS" if passed else "FAIL",
            "worker_ok": worker_ok,
            "gain_ok": gain_ok,
            "vram_ok": vram_ok,
            "rss_ok": rss_ok,
            "reasons": reasons,
            "host_pipeline_gain_pct": host_gain,
            "overlapped_8bit_gain_pct": ov8_gain,
            "overlapped_offload_gain_pct": ov_off_gain,
            "best_gain_pct": best_gain,
            "vram_reported_diff_mib": vram_rep_diff,
            "vram_cuda_diff_mib": vram_cuda_diff,
            "vram_regression_mib": vram_regression,
            "rss_delta_mib": rss_delta,
        }
    return gates


def _fmt_num(val: Optional[float], spec: str = ".1f", suffix: str = "") -> str:
    if val is None:
        return "–"
    return f"{val:{spec}}{suffix}"


def _fmt_pct(val: Optional[float]) -> str:
    if val is None:
        return "–"
    return f"{val:+.1f}%"


def render_markdown_report(
    results: Dict[str, Dict[str, Any]],
    gates: Dict[str, Dict[str, Any]],
    order: Sequence[str],
    args: argparse.Namespace,
) -> str:
    """Render crisp Markdown comparison tables matching ORTHOGONALITY_REPORT.md style."""
    # Find device metadata from first successful worker
    dev_str = "unknown GPU"
    for label in order:
        d = results[label].get("device")
        if d:
            dev_str = (
                f"{d['name']} ({d['target_arch']}, {d['sm_count']} SMs, "
                f"{d['total_vram_mib']:.0f} MiB VRAM)"
            )
            break

    lines: List[str] = [
        "# `xla1080` Multi-Runtime Benchmark & Adoption Gate",
        "",
        (
            f"Device: **{dev_str}** | Model: `134M` (`B={args.batch_size}, N={args.seq_len}`, "
            f"`RematPolicy.full()`, `streaming_optimizer=True`) | "
            f"Workers: `{args.threads}` threads (`oversample={args.oversample}`) | "
            f"Warmup/Iters: `{args.warmup}/{args.iters}` | Baseline: `cp314`."
        ),
        "",
        "## 1. FFI Dispatch, `train_step` Overhead & Overlapped Pipeline Throughput",
        "",
        (
            "| Runtime | Status | GIL | `sm_count` (ns) | `arena.used` (ns) | "
            "`ev.record` (ns) | 134M GPU (ms) | Wall−GPU (µs) | 134M (tok/s) | "
            "Host Tok (b/s) | Overlap 8-bit (tok/s) | Overlap Offload (tok/s) |"
        ),
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for label in order:
        res = results[label]
        if res.get("status") != "OK":
            lines.append(
                f"| `{label}` | **FAIL** | – | – | – | – | – | – | – | – | – | – |"
            )
            continue
        interp = res["interpreter"]
        ffi = res["bench_a_ffi"]
        tr = res["bench_a_train_step"]
        pipe = res["bench_b_pipeline"]
        gil_str = "OFF" if interp.get("gil_enabled_after_import") is False else "ON"
        lines.append(
            f"| `{label}` | OK | {gil_str} "
            f"| {ffi['ctx_props_sm_count_ns']:.1f} "
            f"| {ffi['arena_used_ns']:.1f} "
            f"| {ffi['timing_event_record_ns']:.1f} "
            f"| {tr['gpu_ms_median']:.2f} "
            f"| {tr['wall_minus_gpu_us_median']:.1f} "
            f"| {tr['tok_per_s_wall']:.1f} "
            f"| {pipe['standalone']['batches_per_s']:.2f} "
            f"| {pipe['overlapped_adamw8bit']['tok_per_s']:.1f} "
            f"| {pipe['overlapped_adamw8bit_offload']['tok_per_s']:.1f} |"
        )

    lines.extend(
        [
            "",
            "## 2. Memory Safety & Adoption Gate Verdict (vs `cp314`)",
            "",
            (
                "| Runtime | Host Tok Δ | Overlap 8-bit Δ | Overlap Offload Δ | Best Gain | "
                "VRAM Rep (MiB) | VRAM CUDA Δ (MiB) | VRAM vs `cp314` | "
                "Peak RSS `VmHWM` (MiB) | RSS vs `cp314` | Adoption Gate |"
            ),
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )

    for label in order:
        res = results[label]
        gate = gates[label]
        verdict = gate["verdict"]
        if verdict == "PASS":
            v_cell = "**PASS**"
        elif verdict == "BASELINE":
            v_cell = "BASELINE"
        elif verdict == "NO_BASELINE":
            v_cell = "NO_BASELINE"
        else:
            reason_s = ", ".join(gate.get("reasons", []))
            v_cell = f"**FAIL** ({reason_s})" if reason_s else "**FAIL**"

        if res.get("status") != "OK":
            lines.append(
                f"| `{label}` | – | – | – | – | – | – | – | – | – | {v_cell} |"
            )
            continue

        mem = res["bench_c_memory"]
        vram_diff_str = (
            f"{gate['vram_regression_mib']:+.2f} MiB"
            if gate["vram_regression_mib"] is not None
            else "–"
        )
        rss_diff_str = (
            f"{gate['rss_delta_mib']:+.1f} MiB"
            if gate["rss_delta_mib"] is not None
            else "–"
        )
        lines.append(
            f"| `{label}` "
            f"| {_fmt_pct(gate['host_pipeline_gain_pct'])} "
            f"| {_fmt_pct(gate['overlapped_8bit_gain_pct'])} "
            f"| {_fmt_pct(gate['overlapped_offload_gain_pct'])} "
            f"| {_fmt_pct(gate['best_gain_pct'])} "
            f"| {mem['peak_reported_vram_mib']:.2f} "
            f"| {mem['peak_cuda_vram_delta_mib']:.2f} "
            f"| {vram_diff_str} "
            f"| {_fmt_num(mem.get('vmhwm_after_mib'), '.1f')} "
            f"| {rss_diff_str} "
            f"| {v_cell} |"
        )

    lines.extend(
        [
            "",
            (
                f"Adoption Gate criteria vs `cp314`: (1) worker exit `0` & valid finite losses "
                f"(+ `sys._is_gil_enabled() == False` for `cp315t`), "
                f"(2) `>{GATE_MIN_GAIN_PCT:.0f}%` gain on host-bound pipeline or overlapped training loop, "
                f"(3) `0 MiB` VRAM regression (`<={GATE_MAX_VRAM_REGRESSION_MIB:.1f} MiB` tolerance), "
                f"(4) `<{GATE_MAX_EXTRA_RSS_MIB:.0f} MiB` extra Host RSS (`VmHWM`)."
            ),
        ]
    )
    return "\n".join(lines) + "\n"


def run_driver(args: argparse.Namespace) -> int:
    """Serially orchestrate worker runs across all selected runtimes and evaluate the gate."""
    if args.only:
        selected: List[str] = []
        for raw in args.only.split(","):
            name = raw.strip()
            if not name:
                continue
            if name not in RUNTIME_BY_LABEL:
                valid = ", ".join(RUNTIME_BY_LABEL.keys())
                raise SystemExit(f"Unknown runtime label {name!r}; expected subset of: {valid}")
            if name not in selected:
                selected.append(name)
        if not selected:
            raise SystemExit("--only produced an empty runtime list")
    else:
        selected = [spec.label for spec in RUNTIME_SPECS]

    script_path = Path(__file__).resolve()
    envs_dir = Path(args.envs_dir)
    wheel_dir = Path(args.wheel_dir) if args.wheel_dir else None
    python_repo = Path(args.python_repo) if args.python_repo else None

    results: Dict[str, Dict[str, Any]] = {}
    for label in selected:
        spec = RUNTIME_BY_LABEL[label]
        results[label] = run_single_runtime(
            spec=spec,
            script_path=script_path,
            envs_dir=envs_dir,
            wheel_dir=wheel_dir,
            python_repo=python_repo,
            args=args,
        )

    gates = evaluate_adoption_gate(results, selected)
    markdown = render_markdown_report(results, gates, selected, args)

    print()
    print(markdown, end="")

    report_payload: Dict[str, Any] = {
        "schema_version": 1,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "baseline": "cp314",
        "selected_runtimes": selected,
        "skipped_runtimes": ["pypy", "graalpy"],
        "config": {
            "envs_dir": str(envs_dir),
            "wheel_dir": str(wheel_dir) if wheel_dir else None,
            "python_repo": str(python_repo) if python_repo else None,
            "batch_size": args.batch_size,
            "seq_len": args.seq_len,
            "threads": args.threads,
            "warmup": args.warmup,
            "iters": args.iters,
            "ffi_iters": args.ffi_iters,
            "ffi_trials": args.ffi_trials,
            "standalone_batches": args.standalone_batches,
            "oversample": args.oversample,
            "device": args.device,
        },
        "adoption_gate_thresholds": {
            "min_gain_pct": GATE_MIN_GAIN_PCT,
            "max_vram_regression_mib": GATE_MAX_VRAM_REGRESSION_MIB,
            "max_extra_rss_mib": GATE_MAX_EXTRA_RSS_MIB,
        },
        "adoption_gate": gates,
        "runtimes": results,
        "markdown": markdown,
    }

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report_payload, indent=2) + "\n", encoding="utf-8")
        print(f"Saved JSON report to {out_path}")

    if args.md_out:
        md_path = Path(args.md_out)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(markdown, encoding="utf-8")
        print(f"Saved Markdown report to {md_path}")

    # Return 0 if at least one runtime completed cleanly and no hard crash occurred on all
    any_failed = any(results[lbl].get("status") != "OK" for lbl in selected)
    return 1 if any_failed else 0


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Cross-runtime benchmark and adoption gate for xla1080 on CPython 3.14/3.15/3.15t.",
    )
    # Mode selector
    ap.add_argument(
        "--worker",
        action="store_true",
        help="Run in worker mode inside the current Python interpreter.",
    )
    # Worker options
    ap.add_argument("--label", default="custom", help="Runtime label (worker mode).")
    ap.add_argument("--json-out", help="Output JSON path for worker results.")
    # Driver options
    ap.add_argument(
        "--wheel-dir",
        help="Optional directory containing built xla1080 wheels (cp314/cp315/cp315t).",
    )
    ap.add_argument(
        "--python-repo",
        default=str(DEFAULT_PYTHON_REPO),
        help="Fallback xla1080 Python repository path when not installed in target env.",
    )
    ap.add_argument(
        "--envs-dir",
        default=str(DEFAULT_ENVS_DIR),
        help="Directory containing .envs/{cp314,cp315,cp315t}.",
    )
    ap.add_argument(
        "--only",
        help="Comma-separated subset of runtime labels to run (e.g. cp314,cp315t).",
    )
    ap.add_argument("--out", help="Combined output JSON path (driver mode).")
    ap.add_argument("--md-out", help="Optional Markdown report output path (driver mode).")
    ap.add_argument(
        "--timeout",
        type=int,
        default=600,
        help="Per-worker subprocess timeout in seconds (driver mode).",
    )
    # Shared benchmark parameters
    ap.add_argument("--iters", type=int, default=10, help="Measured train_step iterations.")
    ap.add_argument("--warmup", type=int, default=3, help="Warmup train_step iterations.")
    ap.add_argument("--batch-size", type=int, default=4, help="134M batch size (default: 4).")
    ap.add_argument("--seq-len", type=int, default=512, help="134M sequence length (default: 512).")
    ap.add_argument("--threads", type=int, default=4, help="Producer worker threads (default: 4).")
    ap.add_argument(
        "--ffi-iters",
        type=int,
        default=10_000,
        help="Iterations per FFI microbenchmark trial (default: 10000).",
    )
    ap.add_argument(
        "--ffi-trials",
        type=int,
        default=7,
        help="Number of trials for FFI median calculation (default: 7).",
    )
    ap.add_argument(
        "--standalone-batches",
        type=int,
        default=24,
        help="Number of batches in standalone 4-thread tokenization benchmark (default: 24).",
    )
    ap.add_argument(
        "--oversample",
        type=int,
        default=4,
        help="Candidate token oversampling factor for BPE quality-filter packing (default: 4).",
    )
    ap.add_argument("--device", type=int, default=0, help="CUDA device ordinal (default: 0).")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.worker:
        return run_worker(args)
    return run_driver(args)


if __name__ == "__main__":
    raise SystemExit(main())
