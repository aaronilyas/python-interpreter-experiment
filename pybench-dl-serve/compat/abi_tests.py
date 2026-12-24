"""C-API / buffer-protocol / capsule conformance, run against one build of pbext."""
import gc, importlib, sys, weakref
from _t import raises, impl_detail

sys.path.insert(0, ARGS["dir"])
pb = importlib.import_module(ARGS["mod"])
T = pb.Tensor

def collect():
    for _ in range(4): gc.collect()

def test_fingerprints_exact():
    s = pb.Stream(); t = T((8, 4), seed=7)
    u = s.launch(2, s.launch(1, t, t, alpha=.5, shape=(4, 8)), 3.5, inplace=True)
    assert u.fp == 0xAB25E8428DE43AB3 and u.shape == (4, 8) and s.launched == 3 and pb.check_strided(t.select(1, 7, 2)) == 0x680C92A5C7EBA916
    return pb.abi()

def test_argument_errors():
    s, t = pb.Stream(), T((2, 2))
    raises(TypeError, s.launch, 1, t); raises(TypeError, s.launch, 1, t, t, bogus=1, match="bogus"); raises(TypeError, s.launch, 1, "x", t)
    raises(TypeError, s.launch, 1, t, "x"); raises(TypeError, s.launch, 1, t, t, shape=[1]); raises(ValueError, s.launch, 1, t, t, shape=(-1,))
    raises(OverflowError, s.launch, 2**80, t, t); raises(ValueError, T, (1,) * 9); raises(TypeError, T)

def test_exception_through_native_frames():
    class Boom(Exception): pass
    def f(x): raise Boom(x)
    e = raises(Boom, pb.call, f, 5); assert e.args == (5,) and e.__traceback__.tb_next is not None
    assert pb.call(lambda x: pb.call(lambda y: y + 1, x), 1) == 2

def test_subclassing_native_type():
    class P(T):
        def __init__(s, *a, **k): s.tag = "t"
        @property
        def numel(s): return s.shape[0] * s.shape[1]
    p = P((3, 4), seed=1); assert p.numel == 12 and p.tag == "t" and isinstance(pb.Stream().launch(1, p, p), T) and memoryview(p).shape == (3, 4)

def test_buffer_protocol():
    t = T((4, 6), seed=3); m = memoryview(t)
    assert (m.format, m.itemsize, m.shape, m.strides, m.nbytes, m.c_contiguous) == ("I", 4, (4, 6), (24, 4), 96, True)
    v = memoryview(t.select(0, 4, 2)); assert v.strides == (48, 4) and not v.c_contiguous and v.tolist() == m.tolist()[::2]
    m[1, 2] = 77; assert v.tolist() == m.tolist()[::2] and m[1, 2] == 77             # zero-copy, writable
    assert m.tobytes() == b"".join(x.to_bytes(4, "little") for r in m.tolist() for x in r)

def test_buffer_storage_bounds():
    big = pb.Stream().launch(1, T((8, 8)), 1.0)             # 64-byte stub storage, 256-byte view
    raises(BufferError, memoryview, big); raises(BufferError, pb.check_strided, big)

def test_buffer_keeps_owner_alive():
    m = memoryview(T((16, 16), seed=9)); collect(); x = [T((16, 16), seed=i) for i in range(50)]; first = T((16, 16), seed=9)
    assert m.tolist() == memoryview(first).tolist()

def test_check_strided_on_builtin_exporters():
    a = bytearray(range(64)); m = memoryview(a)
    assert pb.check_strided(a) == pb.check_strided(m) and pb.check_strided(m[::2]) != pb.check_strided(m[:32])
    raises(TypeError, pb.check_strided, 5); m.release(); a.append(1)     # check_strided released its own exports

def test_capsule_ownership():
    t = T((2, 3), seed=5); c = t.__pb_dlpack__(); assert pb.live_capsules() == 1
    u = pb.from_dlpack(c); assert pb.live_capsules() == 0 and u.shape == (2, 3); raises(ValueError, pb.from_dlpack, c)
    del t, c; collect(); assert memoryview(u).nbytes == 24
    c = u.__pb_dlpack__(); del c; collect(); assert pb.live_capsules() == 0  # unconsumed: destructor frees it

def test_gc_traverse_through_native_ring():
    class P(T): pass
    p = P((1, 1)); s = pb.Stream(); s.launch(1, p, p); p.s = s; r = weakref.ref(p); del p, s; collect(); assert r() is None

@impl_detail
def test_no_memory_growth():
    def rss():
        with open("/proc/self/statm") as f: return int(f.read().split()[1]) * 4
    s = pb.Stream(); t = T((4, 4))
    def work(n):
        for i in range(n):
            u = s.launch(1, t, t, shape=(4, 4)); pb.from_dlpack(u.__pb_dlpack__()); memoryview(t).release()
    work(60000); collect(); a = rss(); work(120000); collect(); grown = rss() - a; assert grown < 6000, "%d KB" % grown

def test_gil_state_unchanged_by_import():
    f = getattr(sys, "_is_gil_enabled", None)
    if f is None: return "no GIL API"
    import sysconfig
    forced = "-X gil=1" in " ".join(["-X " + k + "=" + str(v) for k, v in getattr(sys, "_xoptions", {}).items()])
    if sysconfig.get_config_var("Py_GIL_DISABLED") and not forced: assert f() is False, "extension import re-enabled the GIL"
    return "gil=%s" % f()

def test_threads_share_native_objects():
    import threading
    s = pb.Stream(); t = T((4, 4), seed=1); errs = []
    def w():
        try:
            for i in range(4000): s.launch(1, t, t); memoryview(t).release()
        except BaseException as e: errs.append(e)
    ts = [threading.Thread(target=w) for _ in range(4)]; [x.start() for x in ts]; [x.join() for x in ts]
    assert not errs and s.launched == 32000, (errs[:1], s.launched)      # operand + result pinned per launch
