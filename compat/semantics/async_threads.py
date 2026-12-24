import asyncio, contextvars, signal, sys, threading, time, warnings, os, queue
from concurrent.futures import ThreadPoolExecutor
from _t import raises, impl_detail

var = contextvars.ContextVar("var", default=0)

def test_contextvars_task_isolation():
    async def child(n):
        var.set(n); await asyncio.sleep(0); assert var.get() == n; return var.get()
    async def main():
        var.set(100); r = await asyncio.gather(*(child(i) for i in range(20))); assert var.get() == 100; return r
    assert asyncio.run(main()) == list(range(20)) and var.get() == 0

def test_context_run():
    c = contextvars.copy_context(); c.run(var.set, 5); assert c[var] == 5 and var.get() == 0
    raises(RuntimeError, c.run, lambda: c.run(int)); t = var.set(3); var.reset(t); assert var.get() == 0

def test_cancellation():
    log = []
    async def w():
        try: await asyncio.sleep(10)
        except asyncio.CancelledError: log.append("c"); await asyncio.sleep(0); log.append("cleanup"); raise
        finally: log.append("f")
    async def main():
        t = asyncio.create_task(w()); await asyncio.sleep(0); t.cancel("why")
        try: await t
        except asyncio.CancelledError as e: log.append(e.args)
        assert t.cancelled()
    asyncio.run(main()); assert log == ["c", "cleanup", "f", ("why",)], log

def test_cancel_before_start_and_shield():
    async def main():
        ran = []
        async def w(): ran.append(1)
        t = asyncio.create_task(w()); t.cancel()
        try: await t
        except asyncio.CancelledError: pass
        assert ran == []
        async def slow(): await asyncio.sleep(0.01); return 5
        inner = asyncio.create_task(slow()); s = asyncio.shield(inner); s.cancel()
        try: await s
        except asyncio.CancelledError: pass
        assert await inner == 5
    asyncio.run(main())

def test_taskgroup():
    log = []
    async def bad(): await asyncio.sleep(0); raise ValueError("b")
    async def long():
        try: await asyncio.sleep(10)
        except asyncio.CancelledError: log.append("cancelled"); raise
    async def main():
        try:
            async with asyncio.TaskGroup() as g: g.create_task(long()); g.create_task(bad())
        except* ValueError as e: log.append(len(e.exceptions))
    asyncio.run(main()); assert log == ["cancelled", 1]

def test_timeout():
    async def main():
        try:
            async with asyncio.timeout(0.01): await asyncio.sleep(5)
        except TimeoutError: return "t"
    assert asyncio.run(main()) == "t"

def test_loop_ordering():
    async def main():
        log = []; loop = asyncio.get_running_loop()
        for i in range(5): loop.call_soon(log.append, i)
        loop.call_later(0.002, log.append, "late"); await asyncio.sleep(0); await asyncio.sleep(0.01)
        assert log == [0, 1, 2, 3, 4, "late"]
        q = asyncio.Queue(1); out = []
        async def prod():
            for i in range(5): await q.put(i)
        p = asyncio.create_task(prod())
        for _ in range(5): out.append(await q.get())
        await p; assert out == [0, 1, 2, 3, 4]
    asyncio.run(main())

def test_async_generator_finalisation():
    log = []
    async def ag():
        try:
            for i in range(5): yield i
        finally: await asyncio.sleep(0); log.append("closed")
    async def main():
        g = ag()
        async for x in g:
            if x == 2: break
        await g.aclose(); assert [x async for x in ag()] == [0, 1, 2, 3, 4]
    asyncio.run(main()); assert log == ["closed", "closed"]

def test_eager_and_exceptions_gather():
    async def f(i):
        if i % 2: raise ValueError(i)
        return i
    r = asyncio.run(asyncio.wait_for(_g(f), 5)); assert [type(x).__name__ if isinstance(x, Exception) else x for x in r] == [0, "ValueError", 2, "ValueError"]
async def _g(f): return await asyncio.gather(*(f(i) for i in range(4)), return_exceptions=True)

def test_streams_roundtrip():
    async def main():
        async def h(r, w):
            while (l := await r.readline()): w.write(l.upper()); await w.drain()
            w.close()
        s = await asyncio.start_server(h, "127.0.0.1", 0); port = s.sockets[0].getsockname()[1]
        r, w = await asyncio.open_connection("127.0.0.1", port); w.write(b"ab\ncd\n"); assert await r.readline() == b"AB\n" and await r.readline() == b"CD\n"
        w.close(); await w.wait_closed(); s.close()
    asyncio.run(main())

def test_signal_in_main_thread():
    got = []
    old = signal.signal(signal.SIGUSR1, lambda s, f: got.append((s, threading.current_thread() is threading.main_thread(), f is not None)))
    try:
        t = threading.Thread(target=os.kill, args=(os.getpid(), signal.SIGUSR1)); t.start(); t.join()
        end = time.monotonic() + 5
        while not got and time.monotonic() < end: sum(range(100))
    finally: signal.signal(signal.SIGUSR1, old)
    assert got == [(signal.SIGUSR1, True, True)], got

def test_signal_interrupts_hot_loop():
    class Stop(Exception): pass
    def h(s, f): raise Stop
    old = signal.signal(signal.SIGALRM, h)
    try:
        signal.setitimer(signal.ITIMER_REAL, 0.05)
        def spin():
            i = 0
            while True: i += 1
        raises(Stop, spin)
    finally: signal.setitimer(signal.ITIMER_REAL, 0); signal.signal(signal.SIGALRM, old)

def test_warnings_isolation():
    def f(): warnings.warn("w", DeprecationWarning, stacklevel=2)
    with warnings.catch_warnings(record=True) as r:
        warnings.simplefilter("always"); f(); f()
    assert len(r) == 2 and r[0].filename == __file__
    with warnings.catch_warnings(): warnings.simplefilter("error"); raises(DeprecationWarning, f)

def test_threads_atomic_containers():
    L, D, n = [], {}, 4
    winners = []
    def w(k):
        for i in range(3000): L.append(i); winners.append(D.setdefault(i, (k, i)))
    ts = [threading.Thread(target=w, args=(k,)) for k in range(n)]; [t.start() for t in ts]; [t.join() for t in ts]
    assert len(L) == 3000 * n and len(D) == 3000 and all(D[v[1]] == v for v in winners)

def test_threads_locked_counter():
    c = 0; lock = threading.Lock()
    def w():
        nonlocal c
        for _ in range(5000):
            with lock: c += 1
    ts = [threading.Thread(target=w) for _ in range(4)]; [t.start() for t in ts]; [t.join() for t in ts]; assert c == 20000

def test_thread_primitives():
    loc = threading.local(); loc.x = 1; res = []
    t = threading.Thread(target=lambda: res.append(hasattr(loc, "x"))); t.start(); t.join(); assert res == [False]
    r = threading.RLock()
    with r, r: assert not threading.Thread(target=lambda: res.append(r.acquire(blocking=False))).start()
    b = threading.Barrier(3); cv = threading.Condition(); ready = []
    def w(i):
        b.wait()
        with cv: ready.append(i); cv.notify_all()
    [threading.Thread(target=w, args=(i,)).start() for i in range(2)]; b.wait()
    with cv: assert cv.wait_for(lambda: len(ready) == 2, 5)

def test_thread_excepthook_and_futures():
    got = []; old = threading.excepthook; threading.excepthook = lambda a: got.append(a.exc_type)
    try: t = threading.Thread(target=lambda: 1 / 0); t.start(); t.join()
    finally: threading.excepthook = old
    assert got == [ZeroDivisionError]
    with ThreadPoolExecutor(3) as ex:
        assert list(ex.map(lambda x: x * x, range(10))) == [x * x for x in range(10)]; raises(ZeroDivisionError, ex.submit(lambda: 1 / 0).result)

def test_call_soon_threadsafe():
    async def main():
        loop = asyncio.get_running_loop(); f = loop.create_future()
        threading.Thread(target=lambda: loop.call_soon_threadsafe(f.set_result, 3)).start(); assert await asyncio.wait_for(f, 5) == 3
        assert await asyncio.to_thread(lambda: threading.current_thread() is not threading.main_thread())
    asyncio.run(main())
