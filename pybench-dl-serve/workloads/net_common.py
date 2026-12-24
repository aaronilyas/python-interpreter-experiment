"""Token/checksum functions shared with native/loadgen.c (which recomputes them)."""
from pbcommon import M31

VOCAB = 50257


def token_text(tok, vseed):
    x = (tok * 7919 + vseed) % 1000003
    out = [" "]
    while True:
        out.append(chr(97 + x % 26))
        x //= 26
        if not x:
            break
    r = tok % 16
    if r == 0:
        out.append("\n")
    elif r == 1:
        out.append("\u00e9")
    elif r == 2:
        out.append('"')
    return "".join(out)


def build_vocab(vseed):
    return [token_text(t, vseed) for t in range(VOCAB)]


def stream_state(seed, prompt_ids):
    s = seed
    for t in prompt_ids:
        s = (s * 31 + t) & M31
    return s


class ValidationError(ValueError):
    pass


def _need(cond, msg):
    if not cond:
        raise ValidationError(msg)


def _num(v, lo, hi, name):
    _need(isinstance(v, (int, float)) and not isinstance(v, bool), name + ": number expected")
    _need(lo <= v <= hi, "%s: %r not in [%s, %s]" % (name, v, lo, hi))
    return v


ROLES = frozenset(("system", "user", "assistant", "tool"))
KNOWN = frozenset(("id", "model", "messages", "temperature", "top_p", "max_tokens", "stop", "logit_bias", "stream", "ids"))


def validate_chat(d):
    """Hand-written schema validation, the work pydantic/msgspec do natively."""
    _need(type(d) is dict, "body: object expected")
    for k in d:
        _need(k in KNOWN, "unknown field " + repr(k))
    _need(isinstance(d.get("id"), str) and d["id"], "id")
    _need(isinstance(d.get("model"), str), "model")
    msgs = d.get("messages")
    _need(isinstance(msgs, list) and msgs, "messages")
    for i, m in enumerate(msgs):
        _need(isinstance(m, dict) and m.keys() == {"role", "content"}, "messages[%d]" % i)
        _need(m["role"] in ROLES, "messages[%d].role" % i)
        _need(isinstance(m["content"], str), "messages[%d].content" % i)
    _num(d.get("temperature", 1.0), 0, 2, "temperature")
    _num(d.get("top_p", 1.0), 0, 1, "top_p")
    _need(type(d.get("max_tokens")) is int and 0 < d["max_tokens"] <= 1 << 20, "max_tokens")
    _need(all(isinstance(s, str) for s in d.get("stop", ())), "stop")
    for k, v in d.get("logit_bias", {}).items():
        _need(k.isdigit(), "logit_bias key")
        _num(v, -100, 100, "logit_bias")
    ids = d.get("ids")
    _need(isinstance(ids, list), "ids")
    for t in ids:
        _need(type(t) is int and 0 <= t < VOCAB, "ids item")
    return d


def chat_checksum(d):
    ck = 7
    for m in d["messages"]:
        ck = (ck * 31 + len(m["content"])) & M31
    ck = (ck * 31 + d["max_tokens"]) & M31
    for t in d["ids"]:
        ck = (ck * 31 + t) & M31
    return ck


class Engine:
    """Continuous-batching engine loop: every tick produces one token for every
    active stream and hands it to that stream's queue."""

    def __init__(self, asyncio, vocab):
        self.asyncio = asyncio
        self.vocab = vocab
        self.active = {}
        self.wake = asyncio.Event()
        self.next_id = 0

    def submit(self, body):
        q = self.asyncio.Queue()
        sid = self.next_id
        self.next_id = sid + 1
        self.active[sid] = [stream_state(body["seed"], body["prompt_ids"]), body["max_tokens"], q]
        self.wake.set()
        return q

    async def run(self):
        vocab = self.vocab
        while True:
            if not self.active:
                self.wake.clear()
                await self.wake.wait()
            finished = []
            for sid, st in self.active.items():
                s = st[0] = (st[0] * 1103515245 + 12345) & M31
                st[1] -= 1
                last = st[1] <= 0
                st[2].put_nowait((vocab[(s >> 8) % VOCAB], last))
                if last:
                    finished.append(sid)
            for sid in finished:
                del self.active[sid]
            await self.asyncio.sleep(0)     # yield: consumers must drain before the next tick


def chunk_obj(rid, text, last):
    return {"id": rid, "object": "text_completion.chunk", "created": 1700000000, "model": "pb-7b",
            "choices": [{"index": 0, "delta": {"content": text}, "logprobs": None,
                         "finish_reason": "length" if last else None}]}
