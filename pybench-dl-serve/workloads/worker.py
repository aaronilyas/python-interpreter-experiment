"""Entry point executed by the interpreter under test (IUT).

Protocol (see native/pbdrv.c): config arrives on fd 3, then fixed-size
challenges; a READY frame and one 32-byte digest per challenge go to fd 4.
Nothing here reads a clock - all timing is done by the driver.
"""
import json
import os
import sys


def _read_exact(n, _read=os.read):
    b = _read(3, n)
    while b and len(b) < n:
        more = _read(3, n - len(b))
        if not more:
            return b""
        b += more
    return b


def ready(info=""):
    os.write(4, b"RDY!" + info.encode().ljust(28, b"\0"))


def main():
    n = int.from_bytes(_read_exact(4), "little")
    cfg = json.loads(_read_exact(n))
    sys.path.insert(0, cfg["dir"])
    sys.path[1:1] = cfg.get("path", [])
    mod = __import__(cfg["module"])
    if cfg.get("server"):
        mod.serve(cfg, ready)
        return
    step = mod.setup(cfg)
    ready()
    size = cfg["clen"]
    write = os.write
    while True:
        c = _read_exact(size)
        if len(c) != size:
            break
        write(4, step(c))
    close = getattr(mod, "teardown", None)
    if close:
        close()


if __name__ == "__main__":
    main()
