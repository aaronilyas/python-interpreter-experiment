"""Helpers shared by workloads: a tiny portable RNG and digest helpers."""
import struct
from hashlib import sha256

M31 = 0x7FFFFFFF


class Lcg:
    """31-bit LCG: identical on every VM, independent of `random`'s internals."""

    def __init__(self, seed):
        self.s = seed & M31

    def next(self):
        self.s = s = (self.s * 1103515245 + 12345) & M31
        return s >> 8

    def below(self, n):
        return self.next() % n


def digest_ints(*vals):
    """32-byte digest of non-negative ints < 2**64."""
    return sha256(struct.pack("<%dQ" % len(vals), *vals)).digest()
