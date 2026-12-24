"""Axis 2b - radix-tree prefix cache + paged KV block manager.

Token-granular radix tree (SGLang-style): longest-prefix match, node splitting,
block allocation, pin/unpin by reference count and LRU leaf eviction.
"""
import heapq

from pbcommon import M31, Lcg, digest_ints


class Node:
    __slots__ = ("key", "value", "children", "parent", "ref", "last")

    def __init__(self, key, value, parent, last):
        self.key = key
        self.value = value
        self.children = {}
        self.parent = parent
        self.ref = 0
        self.last = last


def common_prefix(a, b):
    n = min(len(a), len(b))
    if a[:n] == b[:n]:
        return n
    i = 0
    for x, y in zip(a, b):
        if x != y:
            break
        i += 1
    return i


class RadixCache:
    def __init__(self, blocks):
        self.root = Node((), [], None, 0)
        self.free = list(range(blocks - 1, -1, -1))
        self.tick = 0
        self.evicted = 0
        self.splits = 0

    def match(self, toks):
        node, i, out = self.root, 0, []
        self.tick += 1
        while i < len(toks):
            child = node.children.get(toks[i])
            if child is None:
                break
            n = common_prefix(child.key, toks[i:i + len(child.key)])
            if n < len(child.key):
                child = self._split(child, n)
            child.last = self.tick
            out.extend(child.value)
            i += n
            node = child
            if n == 0:
                break
        return node, i, out

    def _split(self, child, n):
        self.splits += 1
        parent = child.parent
        top = Node(child.key[:n], child.value[:n], parent, self.tick)
        top.ref = child.ref
        parent.children[top.key[0]] = top
        child.key = child.key[n:]
        child.value = child.value[n:]
        child.parent = top
        top.children[child.key[0]] = child
        return top

    def insert(self, node, toks, i):
        rest = toks[i:]
        if not rest:
            return node
        if len(self.free) < len(rest):
            self._evict(len(rest) * 4)
        free = self.free
        vals = [free.pop() for _ in rest]
        new = Node(rest, vals, node, self.tick)
        node.children[rest[0]] = new
        return new

    def pin(self, node, d):
        while node is not None:
            node.ref += d
            node = node.parent

    def _evict(self, need):
        heap = []
        stack = [self.root]
        n = 0
        while stack:
            nd = stack.pop()
            if nd.children:
                stack.extend(nd.children.values())
            elif nd.ref == 0 and nd.parent is not None:
                n += 1
                heap.append((nd.last, nd.value[0], nd))
        heapq.heapify(heap)
        free = self.free
        while heap and len(free) < need:
            _, _, nd = heapq.heappop(heap)
            free.extend(nd.value)
            self.evicted += len(nd.value)
            p = nd.parent
            del p.children[nd.key[0]]
            if not p.children and p.ref == 0 and p.parent is not None:
                heapq.heappush(heap, (p.last, p.value[0], p))
        if len(free) < need // 4:
            raise MemoryError("KV pool exhausted")


def setup(cfg):
    rng = Lcg(cfg["seed"])
    systems = [tuple(rng.below(50257) for _ in range(48 + rng.below(160))) for _ in range(24)]
    shots = [tuple(rng.below(50257) for _ in range(16 + rng.below(48))) for _ in range(96)]
    cache = RadixCache(cfg["blocks"])
    inflight = []
    batch = cfg["batch"]
    st = {"ck": 1}

    def step(c):
        toks = memoryview(c).cast("H")
        ck = st["ck"]
        w = len(toks) // batch
        for r in range(batch):
            t = tuple(toks[r * w:(r + 1) * w])
            # Zipf-ish: low-numbered system prompts are far more popular
            prompt = systems[(t[0] % 24) * (t[1] % 24) // 24] + shots[t[2] % 96] + shots[t[3] % 96] + t[4:4 + t[4] % (w - 5) + 1]
            node, hit, blocks = cache.match(prompt)
            cache.pin(node, 1)                       # protect the match while allocating
            leaf = cache.insert(node, prompt, hit)
            cache.pin(node, -1)
            cache.pin(leaf, 1)
            inflight.append(leaf)
            ck = (ck * 31 + hit) & M31
            if blocks:
                ck = (ck * 31 + blocks[-1] + blocks[len(blocks) // 2]) & M31
        while len(inflight) > batch * 4:
            cache.pin(inflight.pop(0), -1)
        st["ck"] = ck
        return digest_ints(ck, len(cache.free), cache.evicted, cache.splits)

    return step
