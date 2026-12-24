"""Axis 2a - continuous-batching scheduler `step()`.

One challenge = the token ids "sampled by the GPU" for the running batch, which
is a genuine data dependency: step N+1 cannot start before the driver has seen
the plan for step N.  Follows the shape of vLLM's scheduler: running requests
first, chunked prefill inside a token budget, priority + FCFS admission,
recompute-style preemption of the lowest-priority sequence when KV blocks run out.
"""
import enum
import heapq
from collections import deque
from dataclasses import dataclass, field

from pbcommon import M31, digest_ints

BLOCK = 16


class Status(enum.IntEnum):
    WAITING = 0
    RUNNING = 1
    PREEMPTED = 2
    FINISHED_STOP = 3
    FINISHED_LENGTH = 4


@dataclass
class SamplingParams:
    max_tokens: int
    stop_token: int
    min_tokens: int = 1


class Request:
    def __init__(self, rid, prompt_len, params, priority, arrival):
        self.rid = rid
        self.prompt_len = prompt_len
        self.params = params
        self.priority = priority
        self.arrival = arrival
        self.status = Status.WAITING
        self.output = []
        self.computed = 0
        self.blocks = []
        self.preemptions = 0

    @property
    def num_tokens(self):
        return self.prompt_len + len(self.output)

    @property
    def is_prefill(self):
        return self.computed < self.prompt_len + len(self.output) - 1

    def __lt__(self, other):
        return (self.priority, self.arrival) < (other.priority, other.arrival)


@dataclass
class Plan:
    scheduled: list = field(default_factory=list)
    preempted: list = field(default_factory=list)
    finished: list = field(default_factory=list)
    prefill_tokens: int = 0
    decode_tokens: int = 0


class BlockPool:
    def __init__(self, n):
        self.free = deque(range(n))
        self.ref = [0] * n

    def grow(self, req, tokens):
        need = (tokens + BLOCK - 1) // BLOCK - len(req.blocks)
        if need <= 0:
            return True
        free = self.free
        if need > len(free):
            return False
        ref = self.ref
        for _ in range(need):
            b = free.popleft()
            ref[b] += 1
            req.blocks.append(b)
        return True

    def release(self, req):
        ref, free = self.ref, self.free
        for b in reversed(req.blocks):
            ref[b] -= 1
            if not ref[b]:
                free.append(b)
        req.blocks.clear()


class Scheduler:
    def __init__(self, max_running, budget, blocks, chunk):
        self.max_running = max_running
        self.budget = budget
        self.chunk = chunk
        self.pool = BlockPool(blocks)
        self.nblocks = blocks
        self.waiting = []
        self.running = []
        self.clock = 0

    def add(self, req):
        heapq.heappush(self.waiting, req)

    def update(self, plan, toks):
        """Apply sampled tokens to the previous plan (GPU -> host)."""
        n = len(toks)
        for i, (req, _) in enumerate(plan.scheduled):
            if req.status is not Status.RUNNING or req.computed < req.num_tokens:
                continue
            t = toks[(i * 7 + 3) % n]
            req.output.append(t)
            p = req.params
            if len(req.output) >= p.max_tokens:
                req.status = Status.FINISHED_LENGTH
            elif t % 509 == p.stop_token and len(req.output) >= p.min_tokens:
                req.status = Status.FINISHED_STOP

    def schedule(self):
        self.clock += 1
        plan = Plan()
        budget = self.budget
        pool = self.pool
        still = []
        for req in self.running:
            if req.status >= Status.FINISHED_STOP:
                pool.release(req)
                plan.finished.append(req.rid)
            else:
                still.append(req)
        running = self.running = still
        i = 0
        while i < len(running) and budget > 0:
            req = running[i]
            n = req.num_tokens - req.computed
            if n > 1:
                n = min(n, self.chunk, budget)
            while not pool.grow(req, req.computed + n):
                victim = max(running, key=lambda r: (r.priority, r.arrival))
                running.remove(victim)
                pool.release(victim)
                victim.status = Status.PREEMPTED
                victim.computed = 0
                victim.preemptions += 1
                plan.preempted.append(victim.rid)
                heapq.heappush(self.waiting, victim)
                if victim is req:
                    break
                if running.index(req) < i:
                    i -= 1
            else:
                self._commit(plan, req, n)
                budget -= n
                i += 1
        while self.waiting and budget > 0 and len(running) < self.max_running and not plan.preempted:
            req = self.waiting[0]
            n = min(req.num_tokens, self.chunk, budget)
            if len(pool.free) * BLOCK < req.num_tokens + self.nblocks // 4 or not pool.grow(req, n):
                break
            heapq.heappop(self.waiting)
            req.status = Status.RUNNING
            running.append(req)
            self._commit(plan, req, n)
            budget -= n
        return plan

    def _commit(self, plan, req, n):
        if req.is_prefill:
            plan.prefill_tokens += n
        else:
            plan.decode_tokens += n
        req.computed += n
        plan.scheduled.append((req, n))


def setup(cfg):
    sched = Scheduler(cfg["max_running"], cfg["budget"], cfg["blocks"], cfg["chunk"])
    state = {"rid": 0, "plan": Plan(), "ck": cfg["seed"] & M31}

    def arrive(a, b, c, now):
        rid = state["rid"]
        state["rid"] = rid + 1
        params = SamplingParams(max_tokens=16 + a % 240, stop_token=b % 509, min_tokens=4)
        sched.add(Request(rid, 8 + (b % 24) * (c % 24), params, c % 3, now))

    seed = cfg["seed"]
    for i in range(cfg["max_running"]):   # start near capacity
        x = (seed + i * 2654435761) & 0xFFFFFFFF
        arrive(x & 0xFFFF, (x >> 8) & 0xFFFF, x >> 16, 0)

    def step(c):
        toks = memoryview(c).cast("H")
        for i in range(c[0] % 9 + (12 if c[1] < 24 else 0)):    # Poisson-ish arrivals with bursts
            arrive(toks[i * 3 + 1], toks[i * 3 + 2], toks[i * 3 + 3], sched.clock)
        sched.update(state["plan"], toks)
        plan = state["plan"] = sched.schedule()
        ck = state["ck"]
        for req, n in plan.scheduled:
            ck = (ck * 31 + req.rid + n) & M31
        for rid in plan.finished:
            ck = (ck * 33 + rid) & M31
        for rid in plan.preempted:
            ck = (ck * 37 + rid) & M31
        state["ck"] = ck
        return digest_ints(ck, len(sched.running), len(sched.waiting), len(sched.pool.free),
                           plan.prefill_tokens, plan.decode_tokens)

    return step
