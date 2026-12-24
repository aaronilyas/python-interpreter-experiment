import gc, sys, weakref, itertools, contextlib, types, importlib.abc, importlib.machinery, importlib.util
from _t import raises, impl_detail

def collect():
    for _ in range(4): gc.collect()

class Obj: pass

def test_weakref_and_callback():
    log = []; o = Obj(); r = weakref.ref(o, log.append)
    assert r() is o; del o; collect(); assert r() is None and log == [r]

def test_weak_containers():
    d = weakref.WeakValueDictionary(); k = weakref.WeakKeyDictionary(); s = weakref.WeakSet()
    a, b = Obj(), Obj(); d["a"] = a; d["b"] = b; k[a] = 1; k[b] = 2; s.add(a); s.add(b)
    del a; collect(); assert list(d) == ["b"] and list(k.values()) == [2] and len(s) == 1

def test_cycle_collection():
    a = Obj(); a.self = a; a.big = [a, {"a": a}]; r = weakref.ref(a); del a; collect(); assert r() is None

@impl_detail
def test_del_resurrection_once():
    keep = []; n = []
    class R:
        def __del__(s): n.append(1); keep.append(s)
    R(); collect(); assert len(keep) == 1; keep.clear(); collect(); assert n == [1]

def test_finalize_and_weakmethod():
    log = []; o = Obj(); weakref.finalize(o, log.append, "x"); del o; collect(); assert log == ["x"]
    class C:
        def m(s): return 7
    c = C(); w = weakref.WeakMethod(c.m); assert w()() == 7; del c; collect(); assert w() is None

def test_gc_disable_keeps_objects_alive():
    L = [Obj() for _ in range(2000)]; rs = [weakref.ref(x) for x in L]; collect(); assert all(r() is x for r, x in zip(rs, L))

@impl_detail
def test_immediate_finalization():
    log = []
    class F:
        def __del__(s): log.append(1)
    def f(): x = F(); return None
    f(); assert log == [1]

@impl_detail
def test_id_stable_and_referrers():
    o = Obj(); h = [o]; assert any(x is h for x in gc.get_referrers(o))

def test_generator_protocol():
    log = []
    def g():
        try:
            x = yield 1
            log.append(x)
            try: yield 2
            except KeyError as e: log.append(repr(e)); yield 3
        finally: log.append("fin")
    it = g(); assert next(it) == 1 and it.send("s") == 2 and it.throw(KeyError("k")) == 3; it.close()
    assert log == ["s", "KeyError('k')", "fin"]; raises(StopIteration, next, it)

def test_yield_from_and_pep479():
    def a(): r = yield from b(); yield ("r", r)
    def b(): yield 1; return 9
    assert list(a()) == [1, ("r", 9)]
    def c(): yield 1; raise StopIteration
    raises(RuntimeError, list, c())

def test_generator_exit_ignored():
    def g():
        while True:
            try: yield 1
            except GeneratorExit: pass
    it = g(); next(it); raises(RuntimeError, it.close)
    try:
        while True: it.throw(ValueError)
    except ValueError: pass

def test_generator_hot_and_deep():
    def nest(n):
        if n: yield from nest(n - 1)
        yield n
    assert sum(sum(nest(60)) for _ in range(100)) == 183000

def test_context_managers():
    log = []
    @contextlib.contextmanager
    def cm(n):
        log.append("+" + n)
        try: yield n
        except ValueError: log.append("caught")
        finally: log.append("-" + n)
    with cm("a") as a, cm("b"): raise ValueError
    assert log == ["+a", "+b", "caught", "-b", "-a"]

def test_scoping():
    x = 1
    def f():
        raises(UnboundLocalError, lambda: g())
    def g(): print(x2); x2 = 1
    f()
    fs = [lambda: i for i in range(3)]; assert [h() for h in fs] == [2, 2, 2]
    ns = {}
    raises(NameError, exec, "class C:\n y = 5\n z = [y for _ in range(1)]", ns)     # class scope is not enclosing
    exec("class C:\n y = 5\n z = [i for i in range(y)]", ns); assert ns["C"].z == [0, 1, 2, 3, 4]
    def cnt():
        n = 0
        def inc(): nonlocal n; n += 1; return n
        return inc
    c = cnt(); [c() for _ in range(5)]; assert c() == 6

def test_evaluation_order():
    log = []
    def t(n): log.append(n); return n
    d = {t(1): t(2), **{t(3): t(4)}}; [0] * 9
    L = [0] * 5; L[t(0)], L[t(1)] = t(7), t(8)
    (lambda *a, **k: 0)(t("a"), *[t("b")], k=t("c"), **{"z": t("d")})
    assert log == [1, 2, 3, 4, 7, 8, 0, 1, "a", "b", "c", "d"], log

def test_itertools_laziness():
    seen = []
    def src():
        for i in range(10): seen.append(i); yield i
    assert list(itertools.islice(map(lambda x: x * 2, src()), 3)) == [0, 2, 4] and seen == [0, 1, 2]
    a, b = itertools.tee(iter(range(4))); assert (next(a), next(a), next(b)) == (0, 1, 0)

def test_import_hooks():
    class F(importlib.abc.MetaPathFinder, importlib.abc.Loader):
        def find_spec(s, name, path, target=None): return importlib.machinery.ModuleSpec(name, s) if name == "pb_virtual" else None
        def create_module(s, spec): return None
        def exec_module(s, m): m.v = 11; m.__getattr__ = lambda n: "dyn:" + n
    f = F(); sys.meta_path.insert(0, f)
    try:
        import pb_virtual
        from pb_virtual import other
        assert pb_virtual.v == 11 and other == "dyn:other"
    finally:
        sys.meta_path.remove(f); sys.modules.pop("pb_virtual", None)

def test_module_replacement():
    m = types.ModuleType("pb_swap"); m.x = 1; sys.modules["pb_swap"] = m
    import pb_swap; n = types.ModuleType("pb_swap"); n.x = 2; sys.modules["pb_swap"] = n
    import pb_swap as q; assert pb_swap.x == 1 and q.x == 2; del sys.modules["pb_swap"]
