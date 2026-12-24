import builtins, copy, pickle, sys, types, abc, enum, dataclasses, functools
from _t import raises, impl_detail

def test_descriptor_priority():
    class Data:
        def __get__(s, o, t): return "data"
        def __set__(s, o, v): o.__dict__["set"] = v
    class NonData:
        def __get__(s, o, t): return "nondata"
    class C: d = Data(); n = NonData()
    c = C(); c.__dict__.update(d=1, n=2); c.d = 9
    assert (c.d, c.n, c.set) == ("data", 2, 9)

def test_set_name_and_init_subclass():
    log = []
    class D:
        def __set_name__(s, o, n): log.append((o.__name__, n))
    class B:
        def __init_subclass__(cls, /, tag=None, **k): super().__init_subclass__(**k); cls.tag = tag
    class C(B, tag="t"): x = D(); y = D()
    assert log == [("C", "x"), ("C", "y")] and C.tag == "t"

def test_metaclass_protocol():
    calls = []
    class M(type):
        @classmethod
        def __prepare__(m, name, bases, **k): calls.append("prepare"); return {"injected": 1}
        def __new__(m, n, b, ns, **k): calls.append("new"); return super().__new__(m, n, b, ns)
        def __init__(c, n, b, ns, **k): calls.append("init"); super().__init__(n, b, ns)
        def __call__(c, *a): calls.append("call"); return super().__call__(*a)
        def __instancecheck__(c, o): return o == 42
        def __getattr__(c, n): return "meta:" + n
    class C(metaclass=M, opt=1): pass
    C()
    assert calls == ["prepare", "new", "init", "call"] and C.injected == 1 and isinstance(42, C) and C.zzz == "meta:zzz"

def test_mro_conflict():
    class A: pass
    class B(A): pass
    raises(TypeError, lambda: type("X", (A, B), {}))
    class D(B, A): pass
    assert [c.__name__ for c in D.__mro__] == ["D", "B", "A", "object"]

def test_cooperative_super():
    out = []
    class A:
        def f(s): out.append("A")
    class B(A):
        def f(s): out.append("B"); super().f()
    class C(A):
        def f(s): out.append("C"); super().f()
    class D(B, C):
        def f(s): out.append("D"); super().f()
    D().f(); assert out == list("DBCA")

def test_monkeypatch_after_warmup():
    class P:
        def v(s): return 1
        k = 10
    p = P()
    def hot(n):
        t = 0
        for _ in range(n): t += p.v() + p.k
        return t
    assert hot(5000) == 55000
    P.v = lambda s: 2
    assert hot(10) == 120
    P.k = 20; assert hot(10) == 220
    p.k = 30; assert hot(10) == 320
    p.v = lambda: 5; assert hot(10) == 350
    del p.k, p.v; assert hot(10) == 220
    P.__getattribute__ = lambda s, n: (lambda: 100) if n == "v" else 0
    assert hot(10) == 1000

def test_builtin_shadow_after_warmup():
    ns = {}
    exec("def f(x):\n return len(x)\n", ns)
    f = ns["f"]
    for _ in range(5000): f("ab")
    ns["len"] = lambda x: 99
    assert f("ab") == 99
    del ns["len"]; assert f("ab") == 2
    orig = builtins.len
    try:
        builtins.len = lambda x: 77
        r = f("ab")
    finally:
        builtins.len = orig
    assert r == 77 and f("ab") == 2

def test_class_reassignment():
    class A:
        def w(s): return "A"
    class B:
        def w(s): return "B"
    a = A(); r = []
    for i in range(3000):
        r.append(a.w())
        if i == 2000: a.__class__ = B
    assert r[2000] == "A" and r[2001] == "B"

def test_type_feedback_flip():
    def add(a, b): return a + b
    for i in range(5000): add(i, 1)
    assert add("a", "b") == "ab" and add(1.5, 1) == 2.5 and add([1], [2]) == [1, 2] and add(2**70, 1) == 2**70 + 1
    class R:
        def __radd__(s, o): return ("radd", o)
    assert add(5, R()) == ("radd", 5)

def test_reflected_subclass_priority():
    class A:
        def __add__(s, o): return "A.add"
        def __radd__(s, o): return "A.radd"
        def __eq__(s, o): return "A.eq"
        __hash__ = None
    class B(A):
        def __radd__(s, o): return "B.radd"
        def __eq__(s, o): return "B.eq"
    assert A() + B() == "B.radd" and (A() == B()) == "B.eq" and 1 + A() == "A.radd"
    raises(TypeError, hash, A())

def test_reentrant_eq_mutates_dict():
    class K:
        def __init__(s, n): s.n = n
        def __hash__(s): return 1
        def __eq__(s, o):
            if armed: armed.clear(); d.pop(victim, None)
            return s.n == getattr(o, "n", None)
    armed = []
    victim = K("v"); d = {K(i): i for i in range(6)}; d[victim] = "v"
    armed.append(1)
    for i in range(6):
        assert d.get(K(i)) == i
    assert victim not in d and len(d) == 6

def test_reentrant_eq_mutates_list():
    class E:
        def __eq__(s, o): L.clear(); return False
    L = [E(), E(), E()]
    assert (5 in L) is False and L == []
    class F:
        def __eq__(s, o): M.append(1) if len(M) < 50 else None; return False
    M = [F(), F()]
    assert M.count("x") == 0

def test_reentrant_hash_raises():
    class H:
        def __hash__(s): raise ZeroDivisionError
    raises(ZeroDivisionError, lambda: {H(): 1}); raises(ZeroDivisionError, lambda: H() in {1})

def test_sort_mutation_detected():
    L = [3, 2, 1, 5, 4]
    def key(x): L.append(x); return x
    raises(ValueError, L.sort, key=key)

def test_dict_iteration_guard():
    d = dict.fromkeys(range(5))
    def f():
        for k in d: d[k + 100] = 1
    raises(RuntimeError, f)

def test_dict_order_and_views():
    d = {}
    for i in (3, 1, 2): d[i] = i
    del d[3]; d[3] = 0
    assert list(d) == [1, 2, 3] and d.keys() & {1, 9} == {1} and list(reversed(d)) == [3, 2, 1] and d.popitem() == (3, 0)

def test_slots_and_dict():
    class S: __slots__ = ("a",)
    s = S(); raises(AttributeError, lambda: s.a); s.a = 1
    raises(AttributeError, setattr, s, "b", 1); assert not hasattr(s, "__dict__")

def test_getattr_fallbacks():
    class G:
        def __getattr__(s, n):
            if n == "boom": raise AttributeError("no " + n)
            return n.upper()
    assert G().abc == "ABC" and not hasattr(G(), "boom")
    class P:
        @property
        def x(s): raise AttributeError("inner")
        def __getattr__(s, n): return "fb:" + n
    assert P().x == "fb:x"

def test_missing_index_length_hint():
    class D(dict):
        def __missing__(s, k): return k * 2
    assert D()[4] == 8 and D().get(4) is None and "%(q)s" % D() == "qq"
    class I:
        def __index__(s): return 3
    assert [0, 1, 2, 3][I()] == 3 and list(range(I())) == [0, 1, 2] and hex(I()) == "0x3"

def test_abc_registration():
    class A(abc.ABC):
        @abc.abstractmethod
        def f(s): ...
        @classmethod
        def __subclasshook__(c, o): return True if hasattr(o, "quack") else NotImplemented
    raises(TypeError, A)
    class Q: quack = 1
    class Z: pass
    assert issubclass(Q, A) and not issubclass(Z, A); A.register(Z); assert issubclass(Z, A)

@dataclasses.dataclass(order=True, slots=True, frozen=True)
class DC:
    a: int
    b: list = dataclasses.field(default_factory=list, compare=False)

class Color(enum.Flag):
    R = 1; G = 2; B = 4

def test_dataclass_enum_pickle():
    d = DC(1, [2])
    assert DC(1) == d and DC(0) < d; raises(dataclasses.FrozenInstanceError, setattr, d, "a", 2)
    for p in range(2, pickle.HIGHEST_PROTOCOL + 1):
        assert pickle.loads(pickle.dumps(d, p)).b == [2] and pickle.loads(pickle.dumps(Color.R | Color.B, p)) == Color.R | Color.B
    assert copy.deepcopy(d).b is not d.b and list(Color.R | Color.G) == [Color.R, Color.G]

def test_deepcopy_cycles():
    a = [1]; a.append(a); b = copy.deepcopy(a); assert b[1] is b and b is not a
    c = pickle.loads(pickle.dumps(a)); assert c[1] is c

def test_function_introspection():
    def f(a, *, k=1): "doc"; z = a; return lambda: z
    f.attr = 3
    g = types.FunctionType(f.__code__.replace(co_name="g"), globals(), "g", None, None)
    g.__kwdefaults__ = {"k": 5}
    assert g(7)() == 7 and f.__doc__ == "doc" and f(1).__closure__[0].cell_contents == 1 and f.__code__.co_kwonlyargcount == 1
    assert functools.partial(f, 2)()() == 2

def test_exec_custom_mapping():
    class M(dict):
        def __getitem__(s, k):
            if k == "magic": return 42
            return super().__getitem__(k)
    ns = M(); exec("r = magic + 1", {"__builtins__": builtins}, ns); assert dict.__getitem__(ns, "r") == 43

def test_match_statement():
    class Pt:
        __match_args__ = ("x", "y")
        def __init__(s, x, y): s.x, s.y = x, y
    def m(v):
        match v:
            case Pt(0, y): return ("y", y)
            case {"k": [a, *r], **rest}: return (a, r, rest)
            case str() | bytes(): return "s"
            case [1, _, *_] if len(v) > 2: return "l"
            case _: return None
    assert m(Pt(0, 3)) == ("y", 3) and m({"k": [1, 2, 3], "z": 0}) == (1, [2, 3], {"z": 0}) and m(b"") == "s" and m([1, 2, 3]) == "l" and m("x") == "s" and m([1, 2]) is None

def test_pep695_generics():
    ns = {}
    exec("class B[T]:\n def f[U](s, x: U) -> T: return x\ntype L[T] = list[T]\n", ns)
    assert ns["B"][int].__args__ == (int,) and ns["B"]().f(3) == 3 and ns["L"].__name__ == "L"

@impl_detail
def test_small_int_and_singleton_identity():
    a = 256; b = int("256"); assert a is b and () is tuple([]) and (None is None)

@impl_detail
def test_getrefcount():
    x = object(); n = sys.getrefcount(x); L = [x] * 5; assert sys.getrefcount(x) == n + 5
