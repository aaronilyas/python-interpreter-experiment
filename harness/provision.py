#!/usr/bin/env python3
"""Provision isolated baseline interpreters + ecosystem libraries.

Downloads are checksum-pinned.  Every library install outcome is recorded in
results/provision.json - a failure becomes `UNSUPPORTED` with the exact reason,
never a silent skip.

    python harness/provision.py                # everything
    python harness/provision.py --only pypy    # one runtime
"""
import argparse, hashlib, json, os, re, subprocess, sys, tarfile, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENVS = ROOT / ".envs"
PBS = "https://github.com/astral-sh/python-build-standalone/releases/download/20261215/"
RUNTIMES = {
    "cp315": dict(url=PBS + "cpython-3.15.3%2B20261215-x86_64-unknown-linux-gnu-install_only.tar.gz",
                  sha="77d546b24ce1aa47a12680ce41ed6daab65f55777fe56de6592a1bab71dbe49f", exe="bin/python3"),
    "cp315t": dict(url=PBS + "cpython-3.15.3%2B20261215-x86_64-unknown-linux-gnu-freethreaded-install_only.tar.gz",
                   sha="5dc714ede24a3be5bd341d3bbc1f67824cd98b1fa994fea0b688dfbb0849615a", exe="bin/python3"),
    "cp314": dict(url=PBS + "cpython-3.14.11%2B20261215-x86_64-unknown-linux-gnu-install_only.tar.gz",
                  sha="a4077fcbc4043af06bde0e6739bacc660dcbacb52d39d0f69287031f6113d018", exe="bin/python3"),
    "pypy": dict(url="https://downloads.python.org/pypy/pypy3.12-v8.1.1-linux64.tar.gz",
                 sha="19c877d8afcdf15bd7a05cb757ed7a8ad78a2f974cbbef942c3fc7b1c8586b99", exe="bin/pypy3"),
    "graalpy": dict(url="https://github.com/oracle/graalpython/releases/download/graal-25.6.5/graalpy3.13-25.6.5-linux-amd64.tar.gz",
                    sha="c8f10df34606a4c0b19b75ad2e2ff9c75b2215b372bc21b36763b89d3adf5568", exe="bin/graalpy"),
}
# (distribution, import name, extra pip args)
LIBS = [
    ("numpy", "numpy", []),
    ("pydantic", "pydantic", []),
    ("msgspec", "msgspec", []),
    ("aiohttp", "aiohttp", []),
    ("httpx", "httpx", []),
    ("uvicorn", "uvicorn", []),
    ("pyzmq", "zmq", []),
    ("msgpack", "msgpack", []),
    ("uvloop", "uvloop", []),
    # psutil / cryptography ship abi3 wheels: a real-world stable-ABI check.
    ("psutil", "psutil", []),
    ("cryptography", "cryptography", []),
    # cu126 is the last CUDA line with kernels for Pascal (GTX 10xx) GPUs.
    ("torch==2.14.1+cu126", "torch", ["--extra-index-url", "https://download.pytorch.org/whl/cu126"]),
]
PROBE = """
import importlib, sys
m = importlib.import_module(sys.argv[1])
g = getattr(sys, "_is_gil_enabled", lambda: None)()
print("VERSION", getattr(m, "__version__", getattr(m, "version", "?")), "GIL_AFTER_IMPORT", g)
"""


def fetch(name, spec):
    dl = ENVS / "dl"; dl.mkdir(parents=True, exist_ok=True)
    f = dl / f"{name}.tgz"
    if not f.exists():
        print("fetch", spec["url"], flush=True)
        urllib.request.urlretrieve(spec["url"], f)
    got = hashlib.sha256(f.read_bytes()).hexdigest()
    if got != spec["sha"]:
        raise SystemExit(f"checksum mismatch for {name}: {got}")
    base = ENVS / "base" / name
    if not (base / spec["exe"]).exists():
        base.mkdir(parents=True, exist_ok=True)
        with tarfile.open(f) as t:
            for m in t.getmembers():
                parts = m.name.split("/", 1)
                if len(parts) < 2 or not parts[1]:
                    continue
                m.name = parts[1]
                if m.islnk():
                    m.linkname = m.linkname.split("/", 1)[1]
                t.extract(m, base, filter="tar")
    return base / spec["exe"]


def reason(text):
    """The most specific error line in a pip/import log."""
    lines = [l.strip() for l in text.splitlines() if l.strip() and not l.strip().startswith(("warning:", "WARNING"))]
    pats = [r"No matching distribution", r"requires a different Python", r"fatal error:", r"\berror(?:\[E\d+\])?: ", r"ERROR: .*(?:[Ff]ailed|[Nn]o )",
            r"^(?:\w+\.)*\w*(?:Error|Exception)\b.*"]
    for p in pats:
        hits = [l for l in lines if re.search(p, l) and "subprocess-exited" not in l]
        if hits:
            return hits[0][:400]
    return (lines[-1] if lines else "no output")[:400]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only")
    ap.add_argument("--libs", help="comma-separated import names; others keep their recorded outcome")
    ap.add_argument("--timeout", type=int, default=1500, help="seconds per library install (source builds)")
    a = ap.parse_args()
    out = ROOT / "results" / ("provision.json" if not a.only else f"provision.{a.only}.json")
    logs = ROOT / "results" / "provision_logs"; logs.mkdir(parents=True, exist_ok=True)
    tmp = ENVS / "tmp"; tmp.mkdir(parents=True, exist_ok=True)  # /tmp is often a small tmpfs: a quota error is not UNSUPPORTED
    rec = json.loads(out.read_text()) if a.libs and out.exists() else {}
    for name, spec in RUNTIMES.items():
        if a.only and a.only != name:
            continue
        exe = fetch(name, spec)
        venv = ENVS / name
        if not (venv / "bin/python").exists():
            subprocess.run([str(exe), "-m", "venv", str(venv)], check=True)
        py = str(venv / "bin/python")
        r = rec.setdefault(name, {"url": spec["url"], "sha256": spec["sha"], "libs": {}})
        for dist, mod, extra in LIBS:
            if a.libs and mod not in a.libs.split(","):
                continue
            t0 = time.time()
            env = dict(os.environ, PIP_DISABLE_PIP_VERSION_CHECK="1", TMPDIR=str(tmp))
            try:
                p = subprocess.run([py, "-m", "pip", "install", "--prefer-binary", *extra, dist],
                                   capture_output=True, text=True, timeout=a.timeout, env=env)
                rc, log = p.returncode, p.stdout + "\n" + p.stderr
            except subprocess.TimeoutExpired as e:
                rc, log = -1, ((e.stdout or b"").decode(errors="replace") + f"\nerror: install exceeded {a.timeout}s")
            if rc == 0:
                p = subprocess.run([py, "-c", PROBE, mod], capture_output=True, text=True, timeout=300)
                log += "\n--- import probe ---\n" + p.stdout + p.stderr
                m = re.search(r"VERSION (\S+) GIL_AFTER_IMPORT (\S+)", p.stdout)
                if p.returncode == 0 and m:
                    info = {"status": "OK", "version": m[1], "gil_after_import": {"True": True, "False": False}.get(m[2])}
                else:
                    info = {"status": "UNSUPPORTED", "stage": "import", "reason": reason(p.stderr) if p.returncode >= 0 else f"killed by signal {-p.returncode}"}
            else:
                info = {"status": "UNSUPPORTED", "stage": "install", "reason": reason(log)}
            stem = re.split("==", dist)[0].lower()
            files = [x.rsplit("/", 1)[-1].removeprefix("filename=") for x in re.findall(r"\S+\.(?:whl|tar\.gz)", log)]
            files = [x for x in files if x.lower().startswith(stem + "-")]
            info["artifact"] = next((x for x in files if x.endswith(".whl")), files[0] if files else None)
            if "Disk quota exceeded" in log or "No space left" in log:
                raise SystemExit(f"{name}/{mod}: host ran out of disk; fix that and rerun (not an interpreter limitation)")
            info["install_s"] = round(time.time() - t0, 1)
            r["libs"][mod] = info
            (logs / f"{name}.{mod}.log").write_text(log[-20000:].replace(str(Path.home()), "~"))
            print(name, mod, info, flush=True)
            out.write_text(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
