"""Per-run source perturbation.

Rewrites every workload module so that function names, local names, constants
tables, line numbers and code-object hashes differ for every seed, while the
executed operations stay the same.  An interpreter therefore cannot recognise a
benchmark by file name, symbol name or bytecode hash."""
import ast
import random


class _Collect(ast.NodeVisitor):
    def __init__(self):
        self.cand, self.block, self.depth = set(), set(), 0

    def visit_FunctionDef(self, n):
        (self.cand if self.depth == 0 else self.block).add(n.name)
        for d in n.decorator_list:
            self.visit(d)
        self.visit(n.args)
        self.depth += 1
        for s in n.body:
            if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self.cand.add(s.name)
                self._inner(s)
            else:
                self.visit(s)
        self.depth -= 1

    visit_AsyncFunctionDef = visit_FunctionDef

    def _inner(self, s):
        self.visit(s.args)
        self.depth += 1
        for x in s.body:
            if isinstance(x, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self.cand.add(x.name)
                self._inner(x)
            else:
                self.visit(x)
        self.depth -= 1

    def visit_ClassDef(self, n):
        (self.cand if self.depth == 0 else self.block).add(n.name)
        for b in n.bases + n.keywords + n.decorator_list:
            self.visit(b)
        for s in n.body:
            if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self.block.add(s.name)
                self._inner(s)
            else:
                for x in ast.walk(s):
                    if isinstance(x, ast.Name):
                        self.block.add(x.id)

    def visit_Name(self, n):
        if isinstance(n.ctx, ast.Store) and self.depth:
            self.cand.add(n.id)

    def visit_arg(self, n):
        self.block.add(n.arg)
        self.generic_visit(n)

    def visit_Attribute(self, n):
        self.block.add(n.attr)
        self.generic_visit(n)

    def visit_keyword(self, n):
        if n.arg:
            self.block.add(n.arg)
        self.generic_visit(n)

    def visit_alias(self, n):
        self.block.add((n.asname or n.name).split(".")[0])

    def visit_ExceptHandler(self, n):
        if n.name:
            self.block.add(n.name)
        self.generic_visit(n)

    def visit_Constant(self, n):
        if isinstance(n.value, str) and n.value.isidentifier():
            self.block.add(n.value)       # may be used via globals()/getattr

    def visit_Global(self, n):
        self.block.update(n.names)

    visit_Nonlocal = visit_Global


class _Rename(ast.NodeTransformer):
    def __init__(self, m, rnd):
        self.m, self.rnd = m, rnd

    def _func(self, n):
        n.name = self.m.get(n.name, n.name)
        self.generic_visit(n)
        return n

    visit_FunctionDef = visit_AsyncFunctionDef = visit_ClassDef = _func

    def visit_Name(self, n):
        n.id = self.m.get(n.id, n.id)
        return n


PROTECT = {"setup", "serve", "teardown", "main", "ready", "child", "chat", "binary", "amain", "response"}


def perturb_all(sources, seed):
    """{module: source} -> {module: perturbed source}; cross-module names kept."""
    rnd = random.Random(f"perturb:{seed}")
    trees = {k: ast.parse(v) for k, v in sources.items()}
    protect = set(PROTECT)
    for t in trees.values():
        for n in ast.walk(t):
            if isinstance(n, ast.ImportFrom):
                protect.update(a.name for a in n.names)
    out = {}
    for k, t in trees.items():
        c = _Collect()
        c.visit(t)
        names = sorted(x for x in c.cand - c.block - protect if not x.startswith("__"))
        m = {x: "%s_%06x" % (x[0] if x[0] != "_" else "u", rnd.getrandbits(24)) for x in names}
        assert len(set(m.values())) == len(m)
        t = _Rename(m, rnd).visit(t)
        for n in t.body:
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                salt = ast.parse("_salt = %d" % rnd.getrandbits(30)).body[0]
                at = 1 if isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant) else 0
                n.body.insert(at, salt)
        pad = "\n" * rnd.randrange(1, 40)
        out[k] = pad + ast.unparse(ast.fix_missing_locations(t)) + "\n"
    return out
