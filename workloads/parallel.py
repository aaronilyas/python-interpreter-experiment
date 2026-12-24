"""Axis 4 - in-process thread scaling.

  preproc    independent documents: BPE-like merging, grammar masking (big-int
             bitsets) and batch collation.  Every thread owns a private copy of
             the tables, so nothing but the work queue is shared: this measures
             whether the VM itself scales.
  contended  same documents, but one set of tables is shared by all threads
             (reference-count / cache-line contention even for reads) together
             with a prefix cache, a metrics registry and an object pool under
             fine-grained locks.

The amount of work per challenge does not depend on the thread count, and all
shared updates commute, so the digest is identical for 1..N threads.
"""
import struct
import threading
from hashlib import sha256
from queue import SimpleQueue

from pbcommon import M31, Lcg


def make_tables(seed):
    rng = Lcg(seed)
    letters = "abcdefghijklmnopqrstuvwxyz"
    words = ["".join(letters[rng.below(26) * rng.below(26) // 26] for _ in range(3 + rng.below(9))) for _ in range(1500)]
    ranks = {}
    for w in words[:700]:
        for n in (2, 3, 4):
            for i in range(len(w) - n + 1):
                for cut in range(1, n):
                    ranks.setdefault((w[i:i + cut], w[i + cut:i + n]), len(ranks))
    masks = [sum(1 << rng.below(2048) for _ in range(64)) for _ in range(16)]
    return words, ranks, masks


def bpe(word, ranks):
    parts = list(word)
    while len(parts) > 1:
        best = None
        at = -1
        for i in range(len(parts) - 1):
            r = ranks.get((parts[i], parts[i + 1]))
            if r is not None and (best is None or r < best):
                best, at = r, i
        if best is None:
            break
        parts[at:at + 2] = [parts[at] + parts[at + 1]]
    return parts


def tok_id(piece):
    h = 5381
    for ch in piece:
        h = (h * 33 + ord(ch)) & 0xFFFF
    return h


def process(doc, words, ranks, masks, lookup):
    """tokenise -> grammar-mask -> collate one document; returns bytes"""
    s, n = doc
    ids = []
    nw = len(words)
    for _ in range(n):
        s = (s * 1103515245 + 12345) & M31
        ids.extend(lookup(words[(s >> 8) % nw]))
    mask = (1 << 2048) - 1
    allowed = 0
    for i, t in enumerate(ids):
        mask = (mask & ~masks[t & 15]) | (masks[(t >> 4) & 15] << (i & 7))
        if mask >> (t & 2047) & 1:
            allowed += 1
    row = bytearray(1024)
    m = min(len(ids), 511)
    struct.pack_into("<H%dH" % m, row, 0, m, *ids[:m])
    struct.pack_into("<I", row, 1020, allowed)
    return bytes(row)


class SharedState:
    """Sharded prefix cache + metrics registry + object pool."""

    def __init__(self, shards, ranks):
        self.shards = [({}, threading.Lock()) for _ in range(shards)]
        self.ranks = ranks
        self.metrics = {}
        self.mlock = threading.Lock()
        self.pool = []
        self.plock = threading.Lock()

    def lookup(self, word):
        d, lock = self.shards[len(word) % len(self.shards)]
        with lock:
            v = d.get(word)
            if v is not None:
                v[1] += 1
        if v is None:
            with self.plock:
                buf = self.pool.pop() if self.pool else []
            buf.extend(tok_id(p) for p in bpe(word, self.ranks))
            v = [tuple(buf), 1]
            buf.clear()
            with self.plock:
                self.pool.append(buf)
            with lock:
                cur = d.get(word)
                if cur is None:
                    d[word] = v
                else:
                    cur[1] += 1
                    v = cur
        with self.mlock:
            m = self.metrics
            m["tokens"] = m.get("tokens", 0) + len(v[0])
            m["words"] = m.get("words", 0) + 1
        return v[0]

    def drain(self):
        """Per-challenge summary; clears the cache so every challenge does the same work."""
        uses = sum(v[1] for d, _ in self.shards for v in d.values())
        size = sum(len(d) for d, _ in self.shards)
        out = (uses, size, self.metrics.pop("tokens", 0), self.metrics.pop("words", 0))
        for d, _ in self.shards:
            d.clear()
        return out


def setup(cfg):
    words, ranks, masks = make_tables(cfg["seed"])
    nthreads, ndocs, nwords = cfg["threads"], cfg["docs"], cfg["words"]
    contended = cfg["kind"] == "contended"
    shared = SharedState(4, ranks)

    inq, outq = SimpleQueue(), SimpleQueue()
    built = threading.Barrier(nthreads + 1)

    def loop():
        if contended:
            w, r, m, lookup = words, ranks, masks, shared.lookup
        else:
            w, r, m = make_tables(cfg["seed"])       # thread-private replica

            def lookup(word):
                return [tok_id(p) for p in bpe(word, r)]
        built.wait()
        while True:
            item = inq.get()
            if item is None:
                return
            i, doc = item
            try:
                outq.put((i, process(doc, w, r, m, lookup)))
            except BaseException as e:   # surface worker errors in the main thread
                outq.put((i, e))
                raise

    threads = [threading.Thread(target=loop, daemon=True) for _ in range(nthreads)]
    for t in threads:
        t.start()
    built.wait()

    def step(c):
        seeds = struct.unpack("<8I", c)
        for i in range(ndocs):
            inq.put((i, ((seeds[i % 8] + i * 7919) & M31, nwords)))
        rows = [None] * ndocs
        for _ in range(ndocs):
            i, r = outq.get()
            if isinstance(r, BaseException):
                raise r
            rows[i] = r
        h = sha256(b"".join(rows))
        if contended:
            h.update(struct.pack("<4Q", *shared.drain()))
        return h.digest()

    return step
