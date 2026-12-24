import sys, traceback, inspect
from _t import raises, impl_detail

def test_getframe_locals_and_back():
    def inner():
        f = sys._getframe(1)
        return f.f_code.co_name, dict(f.f_locals), f.f_back.f_code.co_name
    def outer(a, b=2):
        c = a + b
        return inner()
    def caller():
        return outer(1)
    name, loc, back = caller()
    assert name == "outer" and back == "caller"
    assert loc["a"] == 1 and loc["b"] == 2 and loc["c"] == 3

def test_getframe_hot():
    # frames must stay observable after the function got compiled/inlined
    def who():
        return sys._getframe(1).f_locals["i"]
    def loop(n):
        s = 0
        for i in range(n):
            s += who()
        return s
    assert loop(6000) == 6000 * 5999 // 2

def test_frame_lineno():
    def f():
        a = sys._getframe().f_lineno
        b = sys._getframe().f_lineno
        return a, b
    a, b = f()
    assert b == a + 1 and a == f.__code__.co_firstlineno + 1

def test_traceback_lines():
    def lvl0(): raise KeyError("x")
    def lvl1(): lvl0()
    try:
        lvl1()
    except KeyError as e:
        tb = traceback.extract_tb(e.__traceback__)
    assert [t.name for t in tb] == ["test_traceback_lines", "lvl1", "lvl0"]
    assert tb[2].lineno == lvl0.__code__.co_firstlineno and tb[1].lineno == lvl1.__code__.co_firstlineno

def test_traceback_hot_path():
    def f(i):
        if i == 4999:
            raise ValueError(i)
        return i
    try:
        for i in range(5000):
            f(i)
    except ValueError as e:
        assert e.args == (4999,) and e.__traceback__.tb_next.tb_frame.f_locals["i"] == 4999

def test_exception_chaining():
    try:
        try:
            1 / 0
        except ZeroDivisionError:
            raise KeyError("k")
    except KeyError as e:
        assert isinstance(e.__context__, ZeroDivisionError) and e.__cause__ is None and not e.__suppress_context__
    try:
        try:
            1 / 0
        except ZeroDivisionError as z:
            raise KeyError("k") from z
    except KeyError as e:
        assert e.__cause__ is e.__context__ and e.__suppress_context__

def test_exc_info_restored():
    try:
        raise ValueError(1)
    except ValueError:
        try:
            raise KeyError(2)
        except KeyError:
            pass
        assert sys.exc_info()[0] is ValueError
    assert sys.exc_info() == (None, None, None)

def test_except_name_unbound():
    try:
        raise ValueError
    except ValueError as e:
        pass
    raises(NameError, lambda: e)

def test_exception_group():
    seen = []
    try:
        raise ExceptionGroup("g", [ValueError(1), ExceptionGroup("h", [TypeError(2), ValueError(3)]), OSError(4)])
    except* ValueError as g:
        seen.append(("V", [x.args[0] for x in g.exceptions if isinstance(x, ValueError)], len(g.exceptions)))
    except* (TypeError, OSError) as g:
        seen.append(("T", len(g.exceptions)))
    assert seen == [("V", [1], 2), ("T", 2)], seen

def test_exception_notes():
    e = ValueError("x"); e.add_note("hello")
    assert "hello" in "".join(traceback.format_exception(e))

def test_finally_override():
    def f():
        for _ in range(3):
            try:
                raise ValueError
            finally:
                break
        return "ok"
    assert f() == "ok"

def test_recursion_error_recoverable():
    def r(n): return r(n + 1) + 1
    for _ in range(3):
        raises(RecursionError, r, 0)
    assert sum(range(10)) == 45

def test_settrace_events():
    ev = []
    def tr(frame, event, arg):
        if frame.f_code.co_name == "target":
            ev.append(event)
        return tr
    def target(x):
        y = x + 1
        return y
    old = sys.gettrace()
    sys.settrace(tr)
    try:
        target(1)
    finally:
        sys.settrace(old)
    assert ev[0] == "call" and ev[-1] == "return" and ev.count("line") == 2, ev

def test_settrace_after_warmup():
    def target(x): return x * 2
    for i in range(5000): target(i)
    ev = []
    sys.settrace(lambda f, e, a: ev.append(e) if f.f_code.co_name == "target" else None)
    try:
        target(1)
    finally:
        sys.settrace(None)
    assert ev == ["call"], ev

def test_generator_frame():
    def g():
        x = 5
        yield x
        x = 6
        yield x
    it = g(); next(it)
    assert it.gi_frame.f_locals["x"] == 5; next(it)
    assert it.gi_frame.f_locals["x"] == 6
    list(it)
    assert it.gi_frame is None

def test_inspect_stack_and_signature():
    def f(a, /, b: int, *c, d=4, **e) -> str: return inspect.stack()[0].function
    assert f(1, 2) == "f"
    assert str(inspect.signature(f)) == "(a, /, b: int, *c, d=4, **e) -> str"

def test_syntax_error_location():
    e = raises(SyntaxError, compile, "x = (1,\n y = 2", "f.py", "exec")
    assert e.filename == "f.py" and e.lineno in (1, 2)

@impl_detail
def test_locals_proxy_writethrough():
    # PEP 667
    def f():
        x = 1
        sys._getframe().f_locals["x"] = 7
        return x
    assert f() == 7

@impl_detail
def test_sys_monitoring():
    m = sys.monitoring; hits = []
    m.use_tool_id(3, "pb")
    try:
        def t(): return 1
        m.register_callback(3, m.events.PY_START, lambda c, o: hits.append(c.co_name))
        m.set_local_events(3, t.__code__, m.events.PY_START)
        t(); t()
    finally:
        m.free_tool_id(3)
    assert hits == ["t", "t"]
