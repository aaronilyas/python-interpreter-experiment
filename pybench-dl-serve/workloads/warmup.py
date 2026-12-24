"""Axis 6b - warm-up curve: chat templating, incremental detokenisation with
stop strings, and FSM-guided decoding.  Polymorphic string/dict/closure code
that starts cold; the driver records the time of every single iteration."""
import json
import re

from pbcommon import Lcg, digest_ints, M31

TOKEN = re.compile(r"\{%\s*(\w+)\s*([^%]*?)\s*%\}|\{\{\s*([^}]*?)\s*\}\}")
TEMPLATE = ("{% for messages %}<|im_start|>{{ role }}\n{% if name %}[{{ name }}] {% end %}{{ content }}<|im_end|>\n"
            "{% end %}{% if tools %}<tools>{% for tools %}{{ name }}:{{ schema }};{% end %}</tools>\n{% end %}<|im_start|>assistant\n")


def compile_template(src):
    """Compile to a closure tree (mini-jinja)."""
    pos = 0
    stack = [("root", None, [])]
    for m in TOKEN.finditer(src):
        if m.start() > pos:
            text = src[pos:m.start()]
            stack[-1][2].append(lambda ctx, out, text=text: out.append(text))
        pos = m.end()
        if m[3]:
            stack[-1][2].append(lambda ctx, out, k=m[3]: out.append(str(ctx.get(k, ""))))
        elif m[1] == "end":
            kind, key, body = stack.pop()
            stack[-1][2].append(make_block(kind, key, body))
        else:
            stack.append((m[1], m[2], []))
    if pos < len(src):
        stack[-1][2].append(lambda ctx, out, text=src[pos:]: out.append(text))
    return stack[0][2]


def make_block(kind, key, body):
    if kind == "for":
        def run(ctx, out):
            for item in ctx.get(key, ()):
                for f in body:
                    f(item, out)
    else:
        def run(ctx, out):
            if ctx.get(key):
                for f in body:
                    f(ctx, out)
    return run


class Detok:
    """Incremental UTF-8 detokeniser that holds back partial code points and
    possible stop-string prefixes."""

    def __init__(self, stops):
        self.stops = stops
        self.buf = b""
        self.text = ""
        self.sent = 0
        self.stopped = False

    def feed(self, piece):
        self.buf += piece
        try:
            s = self.buf.decode("utf-8")
            self.buf = b""
        except UnicodeDecodeError as e:
            s = self.buf[:e.start].decode("utf-8")
            self.buf = self.buf[e.start:]
        self.text += s
        hold = 0
        for stop in self.stops:
            i = self.text.find(stop, max(0, self.sent - len(stop)))
            if i >= 0:
                self.stopped = True
                self.text = self.text[:i]
                break
            for k in range(min(len(stop) - 1, len(self.text)), 0, -1):
                if self.text.endswith(stop[:k]):
                    hold = max(hold, k)
                    break
        out = self.text[self.sent:len(self.text) - hold]
        self.sent += len(out)
        return out


class Fsm:
    """Lazy DFA for a JSON-like grammar, states memoised on demand."""

    def __init__(self):
        self.cache = {}

    def allowed(self, state, vocab):
        r = self.cache.get(state)
        if r is None:
            depth, expect = state
            r = self.cache[state] = [i for i, p in enumerate(vocab) if self.ok(p, depth, expect)]
        return r

    @staticmethod
    def ok(piece, depth, expect):
        for ch in piece:
            if ch in b"{[":
                depth += 1
            elif ch in b"}]":
                depth -= 1
                if depth < 0:
                    return False
            elif expect and ch > 200:
                return False
        return depth < 9


def setup(cfg):
    rng = Lcg(cfg["seed"])
    alphabet = [b"a", b"the", b" ", b"\n", b"{", b"}", b"[", b"]", b'"', b":", b",", "é".encode(), "漢".encode()[:2], "漢".encode()[2:], b"##", b"#"]
    vocab = [b"".join(alphabet[rng.below(12)] for _ in range(1 + rng.below(3))) for _ in range(240)] + alphabet
    tools = [{"name": "fn%d" % i, "schema": json.dumps({"type": "object", "properties": {"a%d" % j: {"type": "int"} for j in range(i)}})} for i in range(4)]

    def step(c):
        fsm = Fsm()      # per iteration: memoisation must not masquerade as VM warm-up
        render = compile_template(TEMPLATE)
        msgs = [{"role": ("system", "user", "assistant")[b % 3], "content": "m%d " % b * (1 + b % 5), "name": "u%d" % b if b & 1 else ""}
                for b in c[:12]]
        out = []
        for f in render:
            f({"messages": msgs, "tools": tools[:c[0] % 5]}, out)
        prompt = "".join(out)
        ck = sum(prompt.encode()[::7]) & M31
        det = Detok(["###", "\n\n\n"])
        depth, expect = 0, 0
        for b in c[12:]:
            ids = fsm.allowed((depth, expect), vocab)
            piece = vocab[ids[(b * 7 + ck) % len(ids)]]
            depth += sum(ch in b"{[" for ch in piece) - sum(ch in b"}]" for ch in piece)
            expect = b & 1
            try:
                delta = det.feed(piece)
            except UnicodeDecodeError:
                det.buf = b""
                delta = "?"
            if delta:
                ck = (ck * 31 + len(json.dumps({"delta": delta}))) & M31
            if det.stopped:
                det = Detok(["###", "\n\n\n"])
        return digest_ints(ck, len(prompt), len(fsm.cache))

    return step
