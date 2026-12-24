"""Axis 1 - native boundary: eager-op dispatch and zero-copy buffer handoff.

Every op folds all of its arguments into a 64-bit fingerprint inside C, so the
final digest proves that each call happened, in order, with the right values.
"""
import importlib
import struct
from hashlib import sha256

from pbcommon import digest_ints


class Param:
    """Python-side tensor wrapper, the `nn.Parameter`/`Tensor` layer frameworks
    keep on top of the native handle."""
    __slots__ = ("handle", "name", "requires_grad")

    def __init__(self, handle, name, requires_grad=True):
        self.handle = handle
        self.name = name
        self.requires_grad = requires_grad

    @property
    def shape(self):
        return self.handle.shape


def _dispatch(cfg):
    pb = importlib.import_module(cfg["ext"])
    Tensor, stream = pb.Tensor, pb.Stream()
    launch = stream.launch
    shapes = [(4, 8), (8, 4), (2, 16), (1, 32), (2, 2, 8), (2, 4, 4)]
    params = [Param(Tensor(shapes[i % 6], seed=cfg["seed"] + i), "layer.%d.weight" % i) for i in range(48)]
    reps = cfg["reps"]

    def step(c):
        vals = struct.unpack("<8I", c)
        x = Tensor((4, 8), seed=vals[0])
        scale = (vals[1] & 1023) / 1024.0
        for r in range(reps):
            for p in params:
                h = launch(1, x, p.handle)                                      # matmul(x, w)
                h = launch(2, h, scale, alpha=0.5)                              # h * scalar
                shp = h.shape
                x = launch(3, h, p.handle, alpha=scale, shape=(shp[1], shp[0]))  # add + reshape
                if p.requires_grad:
                    launch(4, x, h, alpha=-0.01, inplace=True)                  # x.add_(h, alpha=-lr)
            scale = scale * 0.5 + 0.25
        return digest_ints(x.fp, stream.launched)

    return step


def _buffer(cfg):
    pb = importlib.import_module(cfg["ext"])
    Tensor, check, from_dlpack = pb.Tensor, pb.check_strided, pb.from_dlpack
    base = [Tensor((16, 4 + i % 5), seed=cfg["seed"] + i) for i in range(32)]
    reps = cfg["reps"]
    host = bytearray(4096)

    def step(c):
        acc = 0
        k = c[0] % 7
        fold = c[1] | 1
        for r in range(reps):
            for i, t in enumerate(base):
                v = from_dlpack(t.__pb_dlpack__())                # producer -> consumer capsule
                s = v.select(k, 9 + (i + r) % 8, 1 + i % 3)       # native strided view
                acc = (acc * fold + check(s)) & 0xFFFFFFFFFFFFFFFF
                mv = memoryview(s)                                # PEP 3118 export
                if mv.strides[0] % 4 or mv.format != "I" or mv.itemsize != 4:
                    raise AssertionError("bad buffer metadata")
                acc ^= mv.shape[0] * 31 + mv.shape[1] * 7 + mv.strides[0]
                flat = memoryview(host)[i * 64:i * 64 + 64].cast("I")   # host staging buffer
                flat[r & 15] = acc & 0xFFFFFFFF
                acc = (acc + check(flat)) & 0xFFFFFFFFFFFFFFFF
        if pb.live_capsules():
            raise AssertionError("capsule leak")
        return sha256(struct.pack("<Q", acc) + host).digest()

    return step


def setup(cfg):
    return {"dispatch": _dispatch, "buffer": _buffer}[cfg["kind"]](cfg)
