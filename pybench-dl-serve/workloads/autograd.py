"""Axis 2c - define-by-run autograd: build a DAG of small Python nodes with
closures, weakrefs and descriptors, then run the reverse pass in topological
order (dependency counts + sequence-number priority queue, as PyTorch does).

Only IEEE-exact operations (+ - * / abs) are used so digests match bit for bit.
"""
import heapq
import struct
import weakref
from hashlib import sha256


class Checked:
    """Data descriptor: type-checked attribute access with a version bump."""

    def __set_name__(self, owner, name):
        self.slot = "_" + name

    def __get__(self, obj, owner=None):
        if obj is None:
            return self
        return getattr(obj, self.slot)

    def __set__(self, obj, value):
        if not isinstance(value, float):
            raise TypeError("expected float")
        setattr(obj, self.slot, value)
        obj.version += 1


class Tape:
    seq = 0
    enabled = True


class Node:
    __slots__ = ("name", "seq", "inputs", "backward", "out", "__weakref__")

    def __init__(self, name, inputs, backward):
        Tape.seq += 1
        self.name = name
        self.seq = Tape.seq
        self.inputs = inputs
        self.backward = backward
        self.out = None


class Var:
    data = Checked()

    def __init__(self, data, node=None, requires_grad=False):
        self.version = 0
        self.data = data
        self.grad = None
        self.node = node
        self.requires_grad = requires_grad or node is not None
        self.hooks = ()

    @classmethod
    def _make(cls, data, name, inputs, backward):
        if not Tape.enabled or not any(v.requires_grad for v in inputs):
            return cls(data)
        node = Node(name, inputs, backward)
        out = cls(data, node)
        node.out = weakref.ref(out)
        return out

    def __add__(self, o):
        o = o if isinstance(o, Var) else Var(float(o))
        return self._make(self.data + o.data, "add", (self, o), lambda g: (g, g))

    def __sub__(self, o):
        o = o if isinstance(o, Var) else Var(float(o))
        return self._make(self.data - o.data, "sub", (self, o), lambda g: (g, -g))

    def __mul__(self, o):
        o = o if isinstance(o, Var) else Var(float(o))
        a, b = self.data, o.data
        return self._make(a * b, "mul", (self, o), lambda g: (g * b, g * a))

    __radd__ = __add__
    __rmul__ = __mul__

    def softsign(self):
        d = 1.0 + abs(self.data)
        return self._make(self.data / d, "softsign", (self,), lambda g: (g / (d * d),))

    def relu(self):
        pos = self.data > 0.0
        return self._make(self.data if pos else 0.0, "relu", (self,), lambda g: (g if pos else 0.0,))


class Param(Var):
    """Subclass with an accumulate-grad hook (`AccumulateGrad` analogue)."""

    def __init__(self, data):
        super().__init__(data, requires_grad=True)
        self.hooks = (lambda g: g * 0.5,)


def backward(root):
    deps = {}
    stack = [root.node]
    seen = {id(root.node)}
    while stack:
        n = stack.pop()
        for v in n.inputs:
            m = v.node
            if m is not None:
                deps[id(m)] = deps.get(id(m), 0) + 1
                if id(m) not in seen:
                    seen.add(id(m))
                    stack.append(m)
    grads = {id(root.node): 1.0}
    ready = [(-root.node.seq, root.node)]
    visited = 0
    while ready:
        _, n = heapq.heappop(ready)
        visited += 1
        g = grads.pop(id(n))
        out = n.out()
        if out is not None and out.hooks:
            for h in out.hooks:
                g = h(g)
        for v, gi in zip(n.inputs, n.backward(g)):
            m = v.node
            if m is None:
                if v.requires_grad:
                    for h in v.hooks:
                        gi = h(gi)
                    v.grad = gi if v.grad is None else v.grad + gi
                continue
            k = id(m)
            grads[k] = grads[k] + gi if k in grads else gi
            deps[k] -= 1
            if not deps[k]:
                heapq.heappush(ready, (-m.seq, m))
        n.backward = None        # free the graph eagerly, like retain_graph=False
        n.inputs = ()
    return visited


def setup(cfg):
    width, depth = cfg["width"], cfg["depth"]
    seed = cfg["seed"]
    params = [[Param(((seed * 31 + i * 7919 + j * 104729) % 2003 - 1001) / 1001.0) for j in range(4)]
              for i in range(depth)]

    def step(c):
        xs = [Var((b - 128) / 64.0) for b in c[:width]]
        ops = c[width:]
        no = len(ops)
        for i in range(depth):
            w0, w1, w2, bias = params[i]
            nxt = []
            for j in range(width):
                op = ops[(i * width + j) % no]
                a, b = xs[j], xs[(j + 1 + op % 3) % width]
                h = a * w0 + b * w1
                if op & 8:
                    h = h - xs[op % width] * w2
                h = (h + bias).softsign() if op & 16 else (h + bias).relu() * 0.75
                nxt.append(h)
            xs = nxt
        loss = xs[0]
        for x in xs[1:]:
            loss = loss + x
        n = backward(loss) if loss.node is not None else 0
        out = [loss.data, float(n)]
        for ps in params:
            for p in ps:
                g = p.grad or 0.0
                out.append(g)
                p.data = p.data - 0.01 * (g / (1.0 + abs(g)))
                p.grad = None
        return sha256(struct.pack("<%dd" % len(out), *out)).digest()

    return step
