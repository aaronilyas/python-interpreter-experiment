"""Small dependency-free statistics helpers."""
import math
import random


def median(v):
    s = sorted(v)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def quantile(sorted_v, q):
    """Nearest-rank on an already sorted sequence (no interpolation: tails must be observed values)."""
    return sorted_v[min(len(sorted_v) - 1, max(0, math.ceil(q * len(sorted_v)) - 1))]


def cv(v):
    if len(v) < 2:
        return 0.0
    m = sum(v) / len(v)
    return math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1)) / m if m else 0.0


def bootstrap_ci(v, stat=median, n=2000, alpha=0.05, seed=12345):
    if len(v) < 2:
        return [v[0], v[0]] if v else [None, None]
    r = random.Random(seed)
    s = sorted(stat(r.choices(v, k=len(v))) for _ in range(n))
    return [s[int(n * alpha / 2)], s[min(n - 1, int(n * (1 - alpha / 2)))]]


def geomean(v):
    return math.exp(sum(math.log(x) for x in v) / len(v))


def ranks(v):
    idx = sorted(range(len(v)), key=v.__getitem__)
    r = [0.0] * len(v)
    i = 0
    while i < len(idx):
        j = i
        while j + 1 < len(idx) and v[idx[j + 1]] == v[idx[i]]:
            j += 1
        for k in range(i, j + 1):
            r[idx[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def pearson(a, b):
    n = len(a)
    ma, mb = sum(a) / n, sum(b) / n
    sa = math.sqrt(sum((x - ma) ** 2 for x in a))
    sb = math.sqrt(sum((x - mb) ** 2 for x in b))
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (sa * sb) if sa and sb else float("nan")


def spearman(a, b):
    return pearson(ranks(a), ranks(b))
