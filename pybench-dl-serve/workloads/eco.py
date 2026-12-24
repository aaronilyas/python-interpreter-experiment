"""Real-ecosystem workloads.  Reported next to the scored suite, never mixed
into it: they need third-party wheels, so not every runtime can run them.

numpy   small-array ufuncs, strided indexing, buffer handoff
torch   eager tiny-tensor dispatch + autograd (device=cpu|cuda)
rpc     stdlib asyncio server decoding/validating with msgspec
aiohttp / uvicorn   the SSE workload on a real server stack
zmq     ROUTER/DEALER round trips through a worker process
"""
import asyncio
import os
import struct
import subprocess
import sys
from hashlib import sha256

from pbcommon import M31, digest_ints


def _numpy(cfg):
    import numpy as np
    base = [np.arange(24, dtype=np.int64).reshape(4, 6) + i for i in range(16)]
    reps = cfg["reps"]

    def step(c):
        v = np.frombuffer(c, dtype=np.uint32, count=6).astype(np.int64)
        acc = np.zeros((4, 6), dtype=np.int64)
        for r in range(reps):
            for i, a in enumerate(base):
                b = a[1:, ::2]
                acc[:3, :3] += b * int(v[i % 6] & 7)
                acc = np.add(acc, a, out=acc)
                acc ^= a.reshape(4, 6) + v
                if memoryview(b).strides[1] != 16:
                    raise AssertionError("stride")
            acc &= 0xFFFFFFFF
        return sha256(acc.tobytes()).digest()

    return step


def _torch(cfg):
    import torch
    torch.set_num_threads(1)
    dev = cfg["device"]
    if dev == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("torch.cuda.is_available() is False")
    ws = [torch.full((2, 2), float(i % 5 - 2) / 4, device=dev, requires_grad=True) for i in range(16)]
    reps = cfg["reps"]

    def step(c):
        x = torch.tensor([[float(c[0]), 1.0], [float(c[1]), 2.0]], device=dev) / 256
        for r in range(reps):
            h = x
            for w in ws:
                h = (h * w + x).clamp(-4, 4)
            h.sum().backward()
        out = torch.stack([w.grad for w in ws]).cpu()     # also drains the CUDA stream
        for w in ws:
            w.grad = None
        return sha256(out.numpy().tobytes() if cfg.get("np", True) else bytes(out.flatten().tolist())).digest()

    return step


def _zmq(cfg):
    import zmq
    ctx = zmq.Context()
    s = ctx.socket(zmq.DEALER)
    addr = "ipc://" + os.path.join(cfg["tmp"], "z")
    s.bind(addr)
    code = ("import zmq,struct\ns=zmq.Context().socket(zmq.DEALER);s.connect(%r)\n"
            "while 1:\n m=s.recv_multipart()\n if m[0]==b'q': break\n"
            " s.send_multipart([m[0],struct.pack('<Q',sum(struct.unpack('<%%dH'%%(len(m[1])//2),m[1])))])\n" % addr)
    p = subprocess.Popen([sys.executable, *cfg.get("pyargs", []), "-c", code])
    n = cfg["batch"]

    def step(c):
        w = len(c) // n
        for i in range(n):
            s.send_multipart([b"%d" % i, c[i * w:(i + 1) * w]])
        ck = 1
        for i in range(n):
            a, b = s.recv_multipart()
            ck = (ck * 31 + int(a) + int.from_bytes(b, "little")) & M31
        return digest_ints(ck)

    def teardown():
        s.send_multipart([b"q", b""])
        p.wait(10)

    globals()["teardown"] = teardown
    step(bytes(cfg["clen"]))
    return step


def setup(cfg):
    return {"numpy": _numpy, "torch": _torch, "zmq": _zmq}[cfg["kind"]](cfg)


# ---- servers ----
async def _wait_eof():
    loop = asyncio.get_running_loop()
    stop = asyncio.Event()
    loop.add_reader(3, stop.set)
    await stop.wait()
    os._exit(0)


async def _aiohttp(cfg, ready):
    import json
    from aiohttp import web
    from net_common import Engine, build_vocab, chunk_obj
    engine = Engine(asyncio, build_vocab(cfg["vseed"]))
    task = asyncio.create_task(engine.run())

    async def completions(request):
        b = await request.json()
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        resp.enable_chunked_encoding()
        await resp.prepare(request)
        q = engine.submit(b)
        last = False
        while not last:
            text, last = await q.get()
            await resp.write(b"data: " + json.dumps(chunk_obj(b["id"], text, last)).encode() + b"\n\n")
        await resp.write(b"data: [DONE]\n\n")
        await resp.write_eof()
        return resp

    async def health(request):
        return web.Response(text="ok")

    app = web.Application()
    app.router.add_post("/v1/completions", completions)
    app.router.add_get("/health", health)
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0, backlog=4096)
    await site.start()
    ready(str(site._server.sockets[0].getsockname()[1]))
    await _wait_eof()


async def _uvicorn(cfg, ready):
    import json
    import socket
    import uvicorn
    from net_common import Engine, build_vocab, chunk_obj
    engine = Engine(asyncio, build_vocab(cfg["vseed"]))
    task = asyncio.create_task(engine.run())

    async def app(scope, receive, send):
        if scope["path"] == "/health":
            await send({"type": "http.response.start", "status": 200, "headers": [(b"content-length", b"2")]})
            await send({"type": "http.response.body", "body": b"ok"})
            return
        body = b""
        while True:
            m = await receive()
            body += m.get("body", b"")
            if not m.get("more_body"):
                break
        b = json.loads(body)
        await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"text/event-stream")]})
        q = engine.submit(b)
        last = False
        while not last:
            text, last = await q.get()
            await send({"type": "http.response.body", "more_body": True,
                        "body": b"data: " + json.dumps(chunk_obj(b["id"], text, last)).encode() + b"\n\n"})
        await send({"type": "http.response.body", "body": b"data: [DONE]\n\n", "more_body": False})

    sock = socket.socket()
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", 0))
    server = uvicorn.Server(uvicorn.Config(app, log_level="error", loop="asyncio", http="h11", lifespan="off", backlog=4096))
    t = asyncio.create_task(server.serve([sock]))
    while not server.started:
        await asyncio.sleep(0.01)
    ready(str(sock.getsockname()[1]))
    await _wait_eof()


async def _msgspec_rpc(cfg, ready):
    from typing import Annotated, Literal
    import msgspec
    import net_serve

    class Msg(msgspec.Struct, forbid_unknown_fields=True):
        role: Literal["system", "user", "assistant", "tool"]
        content: str

    class Chat(msgspec.Struct, forbid_unknown_fields=True):
        id: str
        model: str
        messages: list[Msg]
        max_tokens: Annotated[int, msgspec.Meta(gt=0)]
        ids: list[Annotated[int, msgspec.Meta(ge=0, lt=50257)]]
        temperature: Annotated[float, msgspec.Meta(ge=0, le=2)] = 1.0
        top_p: Annotated[float, msgspec.Meta(ge=0, le=1)] = 1.0
        stop: list[str] = []
        logit_bias: dict[str, float] = {}
        stream: bool = False

    dec, enc = msgspec.json.Decoder(Chat), msgspec.json.Encoder()

    def chat(body):
        try:
            d = dec.decode(body)
        except msgspec.ValidationError as e:
            return net_serve.response(422, enc.encode({"error": str(e)}))
        ck = 7
        for m in d.messages:
            ck = (ck * 31 + len(m.content)) & M31
        ck = (ck * 31 + d.max_tokens) & M31
        for t in d.ids:
            ck = (ck * 31 + t) & M31
        return net_serve.response(200, enc.encode({"id": d.id, "model": d.model, "checksum": ck}))

    net_serve.chat = chat
    await net_serve.amain(cfg, ready)


def serve(cfg, ready):
    asyncio.run({"aiohttp": _aiohttp, "uvicorn": _uvicorn, "msgspec": _msgspec_rpc}[cfg["kind"]](cfg, ready))
    os._exit(0)
