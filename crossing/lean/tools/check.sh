#!/bin/bash
# Everything. Start it from any folder; it needs Lean 4.30.0 (lean-toolchain) on the PATH and a Python with numpy (PYTHON=<python>, default python3). Is Programs.lean what the .pal files give, the build from nothing, the kernel's second look, the axioms, the replay test, its teeth.
set -eo pipefail
cd "$(dirname "$0")/.."
export PYTHON="${PYTHON:-python3}"; py=$PYTHON
(cd .. && "$py" -c 'import hashlib, sys; [print(hashlib.sha256(open(f, "rb").read()).hexdigest(), f) for f in sys.argv[1:]]' scripts/crossing_env.py scripts/exp310_page.py scripts/crossing_check.py)
cp Crossing/Programs.lean .programs-as-committed
"$py" tools/pal2lean.py
cmp Crossing/Programs.lean .programs-as-committed && echo "Programs.lean is what the .pal files give"
rm .programs-as-committed
lean --version
lake clean; lake build
lake env leanchecker Crossing.Exec Crossing.Game Crossing.Programs Crossing.Play Crossing.Theorem1 Crossing.Teeth && echo "leanchecker: every theorem checked again from the compiled files"
lake env lean Axioms.lean
grep -rnE 'native_decide|sorry|^ *axiom ' Crossing Crossing.lean || echo "no native_decide, no sorry, no axiom of our own"
"$py" tools/games.py | lake env lean --run Replay.lean
tools/teeth.sh
echo ALL DONE
