"""Axis 5 - allocation churn against a large live heap.

Challenge 0 builds the long-lived working set (KV block table + model metadata,
`live` objects).  Every later challenge is one serving step: thousands of
short-lived frames/tokens, reference cycles that only a cycle collector can
free, and mutation of old objects (old->young pointers, i.e. write barriers and
remembered sets).  The driver samples RSS and per-step pauses from outside.
"""
from pbcommon import M31, digest_ints


class BlockMeta:
    def __init__(self, bid, h, owner):
        self.block_id = bid
        self.hash = h
        self.ref = 0
        self.owner = owner
        self.tokens = (h & 0xFFFF, h >> 16)


class Frame:
    __slots__ = ("rid", "text", "ids", "prev")

    def __init__(self, rid, text, ids, prev):
        self.rid = rid
        self.text = text
        self.ids = ids
        self.prev = prev


class Sequence:
    def __init__(self, rid):
        self.rid = rid
        self.group = None
        self.frames = []


class Group:
    def __init__(self, rid, n):
        self.rid = rid
        self.seqs = [Sequence(rid * 4 + i) for i in range(n)]
        for s in self.seqs:
            s.group = self           # cycle: group <-> sequence


def setup(cfg):
    live, churn = cfg["live"], cfg["churn"]
    st = {"ck": cfg["seed"] & M31}
    table = []
    index = {}

    def build(c):
        x = int.from_bytes(c[:4], "little") & M31
        for i in range(live):
            x = (x * 1103515245 + 12345) & M31
            m = BlockMeta(i, x, "layer.%d.blk" % (i % 64))
            table.append(m)
            index[i] = m
        st["ck"] = (st["ck"] + x) & M31
        return digest_ints(st["ck"], len(table))

    def step(c):
        if not table:
            return build(c)
        x = int.from_bytes(c[:4], "little") & M31
        ck = st["ck"]
        for g in range(churn):
            group = Group(g, 2)
            for s in group.seqs:
                prev = None
                for k in range(12):
                    x = (x * 1103515245 + 12345) & M31
                    f = Frame(s.rid, "t%d" % (x & 0xFFF), [x & 0xFF, k, g], prev)
                    s.frames.append(f)
                    prev = f if k % 4 else None
                ck = (ck * 31 + len(s.frames[-1].text) + s.frames[3].ids[0] + s.group.rid) & M31
            m = index[(x >> 4) % live]      # mutate the old generation
            m.owner = s.frames[-1].text
            m.tokens = (x & 0xFFFF, x >> 16)
            m.ref += 1
            ck = (ck + m.hash + m.ref) & M31
        if c[4] < 64:                       # occasionally replace a run of live objects
            at = (x >> 3) % (live - 256)
            for i in range(at, at + 256):
                n = BlockMeta(i, (table[i].hash + x) & M31, table[i].owner)
                table[i] = n
                index[i] = n
        st["ck"] = ck
        return digest_ints(ck, len(table))

    return step
