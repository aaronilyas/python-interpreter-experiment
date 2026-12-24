"""Import + smoke test of one real library: `_t.py lib_tests.py lib=numpy`."""
import sys, importlib.metadata as md
LIB = ARGS["lib"]
DIST = {"zmq": "pyzmq"}.get(LIB, LIB)
from _t import raises

def numpy_():
    import numpy as np, pickle
    a = np.arange(24, dtype=np.float32).reshape(4, 6); m = memoryview(a[:, ::2]); assert m.strides == (24, 8) and m.shape == (4, 3)
    assert (a @ a.T)[1, 1] == 451 and np.add.reduce(a, axis=0).tolist()[0] == 36 and np.frombuffer(bytearray(b"\1\0\0\0"), "<i4")[0] == 1
    b = np.from_dlpack(a); b[0, 0] = 5; assert a[0, 0] == 5 and (pickle.loads(pickle.dumps(a)) == a).all()
    o = np.array([1, "x", None], dtype=object); assert o.tolist() == [1, "x", None]; raises(ValueError, lambda: a.reshape(5, 5))
    class S(np.ndarray): pass
    assert type(a.view(S) + 1) is S and np.vectorize(lambda x: x * 2)([1, 2]).tolist() == [2, 4]

def pydantic_():
    from pydantic import BaseModel, Field, ValidationError, field_validator
    class M(BaseModel):
        id: str; n: int = Field(gt=0); tags: list[str] = []
        @field_validator("id")
        @classmethod
        def up(cls, v): return v.upper()
    m = M.model_validate_json('{"id":"a","n":"3","tags":["x"]}'); assert m.model_dump() == {"id": "A", "n": 3, "tags": ["x"]}
    assert raises(ValidationError, M, id="a", n=0).error_count() == 1 and M.model_json_schema()["required"] == ["id", "n"]

def msgspec_():
    import msgspec
    class S(msgspec.Struct): a: int; b: list[str] = []
    assert msgspec.json.decode(b'{"a":1,"b":["x"]}', type=S) == S(1, ["x"]) and msgspec.msgpack.decode(msgspec.msgpack.encode(S(2)), type=S).a == 2
    raises(msgspec.ValidationError, msgspec.json.decode, b'{"a":"q"}', type=S)

def aiohttp_():
    import asyncio, aiohttp; from aiohttp import web
    async def main():
        async def h(r): return web.json_response({"got": (await r.json())["x"] + 1})
        app = web.Application(); app.router.add_post("/", h); rn = web.AppRunner(app); await rn.setup(); s = web.TCPSite(rn, "127.0.0.1", 0); await s.start()
        port = s._server.sockets[0].getsockname()[1]
        async with aiohttp.ClientSession() as c:
            async with c.post(f"http://127.0.0.1:{port}/", json={"x": 1}) as r: assert (await r.json()) == {"got": 2}
        await rn.cleanup()
    asyncio.run(main())

def httpx_():
    import httpx
    c = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, json={"p": r.url.path}))); assert c.get("http://x/abc").json() == {"p": "/abc"}

def uvicorn_():
    import asyncio, uvicorn, socket
    async def app(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": [(b"content-length", b"2")]}); await send({"type": "http.response.body", "body": b"hi"})
    async def main():
        k = socket.socket(); k.bind(("127.0.0.1", 0)); s = uvicorn.Server(uvicorn.Config(app, log_level="error", lifespan="off", loop="asyncio", http="h11")); t = asyncio.create_task(s.serve([k]))
        while not s.started: await asyncio.sleep(.01)
        r, w = await asyncio.open_connection(*k.getsockname()); w.write(b"GET / HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n"); assert (await r.read()).endswith(b"hi"); s.should_exit = True; await t
    asyncio.run(main())

def zmq_():
    import zmq
    c = zmq.Context(); a, b = c.socket(zmq.PUSH), c.socket(zmq.PULL); p = b.bind_to_random_port("tcp://127.0.0.1"); a.connect(f"tcp://127.0.0.1:{p}")
    a.send_multipart([b"x", bytes(1000)]); assert [len(x) for x in b.recv_multipart()] == [1, 1000]; a.close(0); b.close(0); c.term()

def msgpack_():
    import msgpack; d = {"a": [1, 2.5, None, b"x"], "b": 2**63}; assert msgpack.unpackb(msgpack.packb(d)) == d

def uvloop_():
    import asyncio, uvloop
    async def m(): await asyncio.sleep(0); return type(asyncio.get_running_loop()).__module__
    assert uvloop.run(m()).startswith("uvloop")

def psutil_():
    import psutil, os; assert psutil.Process().pid == os.getpid() and psutil.virtual_memory().total > 0

def cryptography_():
    from cryptography.fernet import Fernet, InvalidToken; f = Fernet(Fernet.generate_key()); assert f.decrypt(f.encrypt(b"x")) == b"x"; raises(InvalidToken, f.decrypt, b"bad")

def torch_():
    import torch
    x = torch.arange(6.0, requires_grad=True); (x.reshape(2, 3) ** 2).sum().backward(); assert x.grad.tolist() == [0, 2, 4, 6, 8, 10]
    class F(torch.autograd.Function):
        @staticmethod
        def forward(c, a): return a * 2
        @staticmethod
        def backward(c, g): return g * 3
    y = torch.ones(2, requires_grad=True); F.apply(y).sum().backward(); assert y.grad.tolist() == [3, 3]
    assert torch.from_dlpack(torch.ones(3)).sum() == 3
    out = "cuda=%s" % torch.cuda.is_available()
    if torch.cuda.is_available(): assert (torch.ones(4, device="cuda") * 2).sum().item() == 8; out += " (" + torch.cuda.get_device_name() + ")"
    return out

def test_smoke():
    extra = globals()[LIB + "_"]()
    d = md.distribution(DIST); tags = [l[5:] for l in (d.read_text("WHEEL") or "").splitlines() if l.startswith("Tag: ")]
    return {"version": d.version, "wheel_tag": tags[0] if tags else None, "gil": getattr(sys, "_is_gil_enabled", lambda: None)(), "extra": extra}
