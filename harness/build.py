"""Compile trusted native tools and the C extension for each ABI/runtime."""
import hashlib
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / ".build"
CC = os.environ.get("CC", "gcc")
EXT_SRC = ROOT / "workloads/ext/pbext.c"
PROBE = """
import sys, sysconfig, json, platform
import importlib.machinery as m
g = sysconfig.get_config_var
print(json.dumps({
 "version": sys.version, "impl": platform.python_implementation(), "impl_name": sys.implementation.name,
 "version_info": list(sys.version_info[:3]), "hexversion": sys.hexversion, "executable": sys.executable,
 "include": sysconfig.get_path("include"), "soabi": g("SOABI"), "ext_suffix": g("EXT_SUFFIX"), "suffixes": m.EXTENSION_SUFFIXES,
 "gil_disabled_build": bool(g("Py_GIL_DISABLED")), "gil_enabled": getattr(sys, "_is_gil_enabled", lambda: None)(),
 "jit": ({"available": sys._jit.is_available(), "enabled": sys._jit.is_enabled()} if hasattr(sys, "_jit") else None),
 "lazy_imports": getattr(sys.flags, "lazy_imports", None),
 "config_args": g("CONFIG_ARGS"), "py_core_cflags": g("PY_CORE_CFLAGS"), "cc": g("CC"),
 "with_mimalloc": g("WITH_MIMALLOC"), "with_pymalloc": g("WITH_PYMALLOC"),
}))"""


class BuildError(RuntimeError):
    pass


def sha(*parts):
    h = hashlib.sha256()
    for p in parts:
        h.update(p.read_bytes() if isinstance(p, Path) else str(p).encode())
        h.update(b"\0")
    return h.hexdigest()[:16]


def _cc(args, out):
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp%d" % os.getpid())
    r = subprocess.run([CC, *args, "-o", str(tmp)], capture_output=True, text=True)
    if r.returncode:
        err = next((l for l in r.stderr.splitlines() if "error" in l), r.stderr.strip()[:300])
        raise BuildError(err.replace(str(Path.home()), "~"))
    tmp.rename(out)
    return out


def tool(name):
    src = ROOT / f"workloads/native/{name}.c"
    out = BUILD / "tools" / f"{name}-{sha(src, CC)}"
    return out if out.exists() else _cc(["-O2", "-pthread", str(src)], out)


def probe(argv, env):
    r = subprocess.run([*argv, "-c", PROBE], capture_output=True, text=True, env=env, timeout=120)
    if r.returncode:
        raise BuildError("interpreter probe failed: " + r.stderr.strip()[-400:])
    return json.loads(r.stdout.strip().splitlines()[-1])


VARIANTS = {"full": ("_pbext", []), "abi3": ("_pbext_abi3", ["-DPy_LIMITED_API=0x030C0000"]),
            "abi3t": ("_pbext_abi3t", ["-DPy_TARGET_ABI3T=0x030F0000"])}


def suffix_for(variant, info):
    sfx = info["suffixes"]
    if variant == "full":
        return info["ext_suffix"] or sfx[0]
    for s in (".%s.so" % variant, ".so"):
        if s in sfx:
            return s
    return sfx[0]


def ext(info, variant):
    """Build the extension with a runtime's own headers -> (dir, module name)."""
    mod, defs = VARIANTS[variant]
    inc = Path(info["include"])
    header = next((p for p in (inc / "patchlevel.h", inc / "Python.h") if p.exists()), None)
    if header is None:
        raise BuildError(f"no Python.h under {inc}")
    d = BUILD / "ext" / f"{info['soabi']}-{variant}-{sha(EXT_SRC, str(inc), header, *defs)}"
    so = d / (mod + suffix_for(variant, info))
    if not so.exists():
        _cc(["-O2", "-fPIC", "-shared", f"-DPBNAME={mod}", *defs, f"-I{inc}", str(EXT_SRC)], so)
    return d, mod


def native_stable_variant(info):
    """abi3 on GIL builds; free-threaded builds only have abi3t."""
    return "abi3t" if info["gil_disabled_build"] else "abi3"


def foreign_ext(built_with, info, variant):
    """Take the binary built against another runtime's headers, only renaming the
    suffix so that `info`'s import system will look at it: a true ABI test."""
    d, mod = ext(built_with, variant)
    so = next(p for p in d.iterdir() if p.name.startswith(mod + "."))
    dst = BUILD / "xabi" / f"{info['soabi']}-{variant}-{sha(so)}"
    dst.mkdir(parents=True, exist_ok=True)
    t = dst / (mod + suffix_for(variant, info))
    if not t.exists():
        t.write_bytes(so.read_bytes())
    return dst, mod
