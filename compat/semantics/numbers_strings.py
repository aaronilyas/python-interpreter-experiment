import math, struct, sys, re, array, operator
from _t import raises, impl_detail

def test_int_boundaries_hot():
    # cross every plausible tagged-int limit inside hot loops
    for bits in (30, 31, 32, 60, 61, 62, 63, 64, 128):
        base = (1 << bits) - 1500
        def up(x, n):
            for _ in range(n): x += 1
            return x
        def down(x, n):
            for _ in range(n): x -= 1
            return x
        assert up(base, 3000) == (1 << bits) + 1500 and down(-base, 3000) == -(1 << bits) - 1500

def test_int_mul_overflow_hot():
    x, y = 3, 3
    for i in range(400):
        x = x * 3; y = (y * 3) % (2**521 - 1)
    assert x == 3**401 and x % (2**521 - 1) == y

def test_int_ops_mixed_sign():
    for a in (7, -7, 2**63, -2**63, 2**64 + 1, -2**65 - 3):
        for b in (3, -3, 2**31, -2**62):
            q, r = divmod(a, b)
            assert q * b + r == a and (r == 0 or (r < 0) == (b < 0)) and a // b == q and a % b == r
    assert -1 >> 100 == -1 and (-2**63) >> 62 == -2 and 1 << 200 == 2**200 and ~(2**63) == -2**63 - 1
    raises(ZeroDivisionError, divmod, 2**70, 0); raises(ValueError, operator.lshift, 1, -1)

def test_int_bitops_big():
    a, b = (1 << 2048) - 12345, (0x5A << 1000) | 7
    assert (a & b) | (a ^ b) == a | b and (a ^ b) ^ b == a and (-a & 0xFFFF) == (-a) % 65536
    assert a.bit_count() == bin(a).count("1") and a.bit_length() == 2048

def test_int_conversion():
    assert int("-0x1F", 16) == -31 and int("1_000") == 1000 and (-2**63).to_bytes(8, "little", signed=True) == b"\0" * 7 + b"\x80"
    raises(OverflowError, (2**64).to_bytes, 8, "big"); assert int.from_bytes(b"\xff\xfe", "big", signed=True) == -2
    assert pow(3, -1, 11) == 4 and pow(2, 1000, 10**9 + 7) == 688423210 and int(1e23) == 99999999999999991611392
    assert int(str(7**400)) == 7**400

def test_int_str_digits_limit():
    raises(ValueError, str, 10**5000); raises(ValueError, int, "1" * 5000)

def test_hash_invariants():
    assert hash(-1) == -2 and hash(1) == hash(1.0) == hash(True) and hash(2**61 - 1) == 0 and hash(0.5) == hash(__import__("fractions").Fraction(1, 2))
    assert hash(float("inf")) == 314159 and {1: "a", 1.0: "b", True: "c"} == {1: "c"}

def test_float_edge():
    nan = float("nan")
    assert nan != nan and nan in [nan] and [nan] == [nan] and math.copysign(1, -0.0) == -1 and str(-0.0) == "-0.0"
    assert repr(0.1 + 0.2) == "0.30000000000000004" and repr(1e16) == "1e+16" and repr(5e-324) == "5e-324" and float("1e400") == math.inf
    assert round(2.5) == 2 and round(-3.5) == -4 and round(2.675, 2) == 2.67 and (-7.5) % 2 == 0.5 and -7 // 2.0 == -4.0
    assert (0.1).hex() == "0x1.999999999999ap-4" and (2**53 + 1) != float(2**53 + 1) and 2**53 + 1 > float(2**53)
    raises(OverflowError, float, 10**400); raises(OverflowError, int, math.inf)

def test_float_int_transition_hot():
    def acc(xs):
        t = 0
        for x in xs: t += x
        return t
    assert acc([1] * 5000 + [0.5]) == 5000.5 and type(acc([1] * 10)) is int and acc([2**62] * 4 + [1.0]) == float(2**64) + 1.0

def test_bool_and_complex():
    assert True + True == 2 and type(True & True) is bool and type(True & 1) is int and (1 + 2j) * (3 - 1j) == 5 + 5j and abs(3 + 4j) == 5.0

def test_struct_layout():
    assert struct.pack("<bHiQd", -1, 65535, -2, 2**64 - 1, 1.5).hex() == "ffffff" + "feffffff" + "ff" * 8 + "000000000000f83f"
    raises(struct.error, struct.pack, "<H", 65536); assert struct.calcsize("@bq") == 16

def test_unicode():
    s = "aé漢😀"
    assert len(s) == 4 and s[3] == "\U0001f600" and s.encode()[-4:] == b"\xf0\x9f\x98\x80" and s[::-1][0] == "😀"
    assert "ß".upper() == "SS" and "İ".lower() == "i̇" and "ǆ".title() == "ǅ" and "ﬁ".casefold() == "fi" and "²".isdigit() and not "²".isdecimal()
    assert b"\xff\x80a".decode("utf-8", "surrogateescape").encode("utf-8", "surrogateescape") == b"\xff\x80a"
    e = raises(UnicodeDecodeError, b"ab\xe6\xbc".decode, "utf-8"); assert (e.start, e.end) == (2, 4)

def test_str_methods():
    assert "a,b,,c".split(",", 2) == ["a", "b", ",c"] and " a  b ".split() == ["a", "b"] and "abcabc".rfind("bc", 0, 5) == 1 and "x".join([]) == ""
    assert "a\x1cb\u2028c\r\nd".splitlines() == ["a", "b", "c", "d"] and "aXbX".replace("X", "", 1) == "abX" and "äb".translate({228: "ae"}) == "aeb"
    assert f"{3.14159:>8.2f}|{255:#06x}|{'q'!r:^5}|{1234567:,}" == "    3.14|0x00ff| 'q' |1,234,567" and "%-5s|%05d|%.3g" % ("a", 42, 1234.5) == "a    |00042|1.23e+03"
    assert b"%b:%d" % (b"x", 5) == b"x:5" and bytes.fromhex("0aFF") == b"\n\xff"

def test_string_build_hot():
    s = ""
    for i in range(3000): s += chr(65 + i % 26)
    t = s; s += "!"; assert len(t) == 3000 and t[-1] != "!" and s.count("A") == 116

def test_regex():
    assert re.findall(r"(?<!\d)(\d+)(?=ms)", "12ms 5s 7ms") == ["12", "7"] and re.sub(r"(\w)(\w)", r"\2\1", "abcd") == "badc"
    m = re.match(r"(?P<k>\w+)=(?P<v>.*?);", "a=b;c"); assert m.groupdict() == {"k": "a", "v": "b"} and m.span("v") == (2, 3)

def test_memoryview():
    b = bytearray(range(24)); m = memoryview(b)
    raises(BufferError, b.append, 1)
    c = m.cast("B", (4, 6)); assert c.shape == (4, 6) and c.strides == (6, 1) and c[1, 2] == 8 and c.tolist()[3][5] == 23
    s = m[2:20:3]; assert s.strides == (3,) and bytes(s) == bytes(range(2, 20, 3)) and not s.contiguous
    m[0:4] = b"wxyz"; assert b[:4] == b"wxyz"; raises(ValueError, m.__setitem__, slice(0, 4), b"no")
    i = m.cast("I"); i[0] = 0x01020304; assert b[:4] == b"\x04\x03\x02\x01"
    for x in (i, s, c, m): x.release()
    b.append(1); raises(ValueError, lambda: m[0])

def test_buffer_from_python_class():
    class B:                                  # PEP 688
        def __init__(s): s.d = bytearray(b"abcd"); s.rel = 0
        def __buffer__(s, flags): return memoryview(s.d)
        def __release_buffer__(s, v): s.rel += 1; v.release()
    b = B()
    with memoryview(b) as m: assert bytes(m) == b"abcd"
    assert b.rel == 1

def test_array_and_ctypes():
    import ctypes
    a = array.array("i", [5, 3, 9, 1]); assert memoryview(a).format == "i"
    CB = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int))
    buf = (ctypes.c_int * 4).from_buffer(a)
    libc = ctypes.CDLL("libc.so.6")
    libc.qsort.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, CB]; libc.qsort.restype = None
    libc.qsort(buf, 4, 4, CB(lambda x, y: x[0] - y[0])); assert list(a) == [1, 3, 5, 9]
