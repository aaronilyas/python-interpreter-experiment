#!/bin/sh
# Reproduce every file under results/ (about 2.5 h on a 4-core i7-7700K).
cd "$(dirname "$0")/.." || exit 1
PY=${PYTHON:-python3}
ALL="cp315 cp315t pypy graalpy cp314 cp315-jit cp315-lazy cp315-nogc cp315-mimalloc cp315t-gil pypy-nojit"
$PY -m harness.envinfo > env_manifest.json
$PY -m harness.selftest --output results/selftest.json || exit 1
for n in $ALL; do $PY run_bench.py --interpreter "$n" --mode full --output "results/full/$n.json"; done
$PY run_bench.py --interpreter cp315 --mode full --no-gate --output results/repeat/cp315.json     # A/A drift check
for n in $ALL; do $PY run_bench.py --interpreter "$n" --mode quick --output "results/quick/$n.json"; done
$PY analysis/memladder.py cp315 cp315-nogc cp315t pypy graalpy --json results/memory_ladder.json
echo ALL-DONE
