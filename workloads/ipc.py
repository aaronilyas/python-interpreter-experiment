"""Axis 3c - multi-process fan-out/fan-in: API server -> engine core -> N workers.

  api    --(unix socket, length-prefixed JSON)-->            engine
  engine --(shared-memory ring + pipe doorbell, struct)-->   worker k
  worker --(shared-memory ring + pipe doorbell, struct)-->   engine
  engine --(unix socket, length-prefixed marshal)-->         api

Children are the same interpreter started with the same flags.
"""
import json
import marshal
import mmap
import os
import socket
import struct
import subprocess
import sys

from pbcommon import M31, digest_ints

SLOT = 512
SLOTS = 64
HDR = struct.Struct("<IIII")       # request id, n, tag, checksum


class Ring:
    """Single-producer/single-consumer ring over mmap; the pipe carries counts."""

    def __init__(self, path, rfd=None, wfd=None):
        fd = os.open(path, os.O_RDWR)
        self.mm = mmap.mmap(fd, SLOT * SLOTS)
        os.close(fd)
        self.view = memoryview(self.mm)
        self.head = 0
        self.rfd = rfd
        self.wfd = wfd

    def put(self, rid, tag, payload):
        off = (self.head % SLOTS) * SLOT
        self.head += 1
        n = len(payload)
        HDR.pack_into(self.mm, off, rid, n, tag, (rid * 31 + n) & M31)
        self.view[off + 16:off + 16 + n] = payload

    def notify(self, n):
        os.write(self.wfd, bytes((n,)))

    def get_batch(self):
        b = os.read(self.rfd, 1)
        if not b:
            return None
        out = []
        for _ in range(b[0]):
            off = (self.head % SLOTS) * SLOT
            self.head += 1
            rid, n, tag, ck = HDR.unpack_from(self.mm, off)
            if ck != (rid * 31 + n) & M31:
                raise AssertionError("ring corruption")
            out.append((rid, tag, bytes(self.view[off + 16:off + 16 + n])))
        return out


def send_msg(sock, b):
    sock.sendall(len(b).to_bytes(4, "little") + b)


def recv_msg(f):
    h = f.read(4)
    if len(h) < 4:
        return None
    return f.read(int.from_bytes(h, "little"))


def worker_main(rpath, wpath, rfd, wfd):
    rx, tx = Ring(rpath, rfd=rfd), Ring(wpath, wfd=wfd)
    while True:
        batch = rx.get_batch()
        if batch is None:
            return
        for rid, tag, payload in batch:
            ids = struct.unpack("<%dH" % (len(payload) // 2), payload)
            s = (sum(ids) * 31 + tag) & M31          # "sampled token"
            tx.put(rid, tag, struct.pack("<II", s, max(ids)))
        tx.notify(len(batch))


def engine_main(sockfd, nworkers, rings):
    sock = socket.socket(fileno=sockfd)
    f = sock.makefile("rb")
    tx = [Ring(p, wfd=w) for p, _, w in rings[:nworkers]]
    rx = [Ring(p, rfd=r) for p, r, _ in rings[nworkers:]]
    while True:
        m = recv_msg(f)
        if m is None:
            return
        reqs = json.loads(m)["requests"]
        counts = [0] * nworkers
        for r in reqs:                                   # shard by request id
            k = r["rid"] % nworkers
            tx[k].put(r["rid"], r["step"], struct.pack("<%dH" % len(r["ids"]), *r["ids"]))
            counts[k] += 1
        for k in range(nworkers):
            if counts[k]:
                tx[k].notify(counts[k])
        done = {}
        for k in range(nworkers):
            if counts[k]:
                for rid, tag, payload in rx[k].get_batch():
                    done[rid] = struct.unpack("<II", payload)
        send_msg(sock, marshal.dumps([(rid, *done[rid]) for rid in sorted(done)], 2))


def _spawn(cfg, args, fds):
    code = "import sys; sys.path.insert(0, %r); import %s as m; m.child(%r)" % (cfg["dir"], __name__, args)
    return subprocess.Popen([sys.executable, *cfg.get("pyargs", []), "-c", code], pass_fds=fds, close_fds=True)


def child(args):
    role = args.pop("role")
    {"engine": engine_main, "worker": worker_main}[role](**args)
    os._exit(0)


def setup(cfg):
    nw = cfg["workers"]
    a, b = socket.socketpair()
    rings = []
    for i in range(nw * 2):
        path = os.path.join(cfg["tmp"], "ring%d" % i)
        with open(path, "wb") as f:
            f.truncate(SLOT * SLOTS)
        rings.append((path, *os.pipe()))
    procs = [_spawn(cfg, dict(role="engine", sockfd=b.fileno(), nworkers=nw, rings=rings),
                    [b.fileno()] + [w for _, _, w in rings[:nw]] + [r for _, r, _ in rings[nw:]])]
    for k in range(nw):
        rp, rr, _ = rings[k]
        wp, _, ww = rings[nw + k]
        procs.append(_spawn(cfg, dict(role="worker", rpath=rp, wpath=wp, rfd=rr, wfd=ww), [rr, ww]))
    b.close()
    for _, r, w in rings:
        os.close(r)
        os.close(w)
    f = a.makefile("rb")
    batch = cfg["batch"]
    st = {"rid": 0, "step": 0}

    def step(c):
        toks = memoryview(c).cast("H")
        w = len(toks) // batch
        st["step"] += 1
        base = st["rid"]
        st["rid"] = base + batch
        reqs = [{"rid": base + i, "step": st["step"], "ids": toks[i * w:(i + 1) * w].tolist(),
                 "params": {"temperature": 0.7, "top_p": 0.95, "stop": ["\n\n"]}} for i in range(batch)]
        send_msg(a, json.dumps({"type": "batch", "requests": reqs}).encode())
        ck = 1
        res = marshal.loads(recv_msg(f))
        for rid, s, m in res:
            ck = (ck * 31 + rid + s + m) & M31
        return digest_ints(ck, len(res))

    def teardown():
        a.shutdown(socket.SHUT_RDWR)
        for p in procs:
            p.wait(20)

    globals()["teardown"] = teardown
    step(bytes(cfg["clen"]))       # readiness barrier: all children are up
    return step
