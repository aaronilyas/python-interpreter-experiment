"""Micro test runner executed by the interpreter under test (no pytest needed).

    python _t.py <file.py> [name=value ...]      -> one JSON line on stdout

Tests are functions named test_*.  `@impl_detail` marks behaviour that the
language reference leaves open but that CPython extensions/libraries commonly
rely on: reported separately, not part of the language gate.
"""
import json
import sys
import traceback


def impl_detail(f):
    f.impl_detail = True
    return f


def raises(exc, f, *a, match=None, **k):
    try:
        f(*a, **k)
    except exc as e:
        if match is not None:
            assert match in str(e), "message %r lacks %r" % (str(e), match)
        return e
    raise AssertionError("%s not raised" % (exc,))


def main(argv):
    sys.modules["_t"] = sys.modules["__main__"]
    path = argv[0]
    ns = {"__name__": "compat_under_test", "ARGS": dict(a.split("=", 1) for a in argv[1:]), "__file__": path}
    mod = type(sys)("compat_under_test")
    mod.__dict__.update(ns)
    sys.modules["compat_under_test"] = mod
    with open(path) as f:
        exec(compile(f.read(), path, "exec"), mod.__dict__)
    res = {}
    for name, fn in list(mod.__dict__.items()):
        if name.startswith("test_") and callable(fn):
            sys.stderr.write("RUN %s\n" % name)       # lets the harness name the culprit after a crash
            sys.stderr.flush()
            r = {"tier": "impl_detail" if getattr(fn, "impl_detail", False) else "language"}
            try:
                out = fn()
                r["status"] = "PASS"
                if out is not None:
                    r["info"] = out
            except BaseException as e:
                tb = traceback.extract_tb(e.__traceback__)
                line = next((t.lineno for t in reversed(tb) if t.filename == path), None)
                r["status"] = "FAIL"
                r["reason"] = ("%s: %s (line %s)" % (type(e).__name__, e, line))[:400]
            res[name[5:]] = r
    sys.stdout.write("\nRESULT " + json.dumps(res) + "\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main(sys.argv[1:])
