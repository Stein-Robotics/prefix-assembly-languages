#!/bin/bash
# The replay test must fail when one clause of the Lean description is wrong. Each case changes one line in a copy and runs the short test.
set -u
cd "$(dirname "$0")/.."
here=$PWD; py="${PYTHON:-python3}"; copy=$here/.lake/teeth
games=$here/.lake/teeth-games.txt
mkdir -p "$here/.lake"
"$py" tools/games.py few > "$games" 2>/dev/null
n=0; caught=0
try() { # name, file, old, new
  rm -r "$copy" 2>/dev/null; mkdir -p "$copy"; cp -r Crossing Replay.lean lakefile.toml "$copy"
  "$py" - "$copy/Crossing/$2" "$3" "$4" <<'P' || { echo "CASE $1: the line was not found"; exit 1; }
import sys
f, a, b = sys.argv[1:]
s = open(f).read()
assert s.count(a) == 1, (s.count(a), a)
open(f, 'w').write(s.replace(a, b))
P
  out=$(cd "$copy" && lake build Crossing.Play Crossing.Programs >/dev/null 2>&1 && lake env lean --run Replay.lean < "$games")
  n=$((n+1)); echo "$out" | grep -q '^REPLAY DIFFERS' && caught=$((caught+1))
  echo "CASE $1: $(echo "$out" | tail -1); $(echo "$out" | grep -m1 DIFFERS | cut -c1-170)"
}
try "nothing changed (must agree)" Game.lean 'cap : Nat ' 'cap : Nat  '
[ $caught = 0 ] || { echo "the unchanged copy differs"; exit 1; }
n=0
try "a push of 11 frames" Game.lean 'push := 12' 'push := 11'
try "a pushed walker is not parked at the kerb" Game.lean 'parked := true, parkAt := s.frame }
    else' 'parked := false, parkAt := s.frame }
    else'
try "parked although the button was let go" Game.lean 'else if a ≠ .up then { s with parked := false }' 'else if a = .down then { s with parked := false }'
try "the green phase one frame longer" Game.lean '(.stopping, 48), (.walk, 48), (.clear, 72)]' '(.stopping, 48), (.walk, 49), (.clear, 71)]'
try "a car can hit a walker who is being pushed" Game.lean 'if s.push = 0 ∧ w.hits' 'if w.hits'
try "the far pavement 2 rows further" Game.lean 'if s.y ≤ 28' 'if s.y ≤ 26'
try "release one frame later" Game.lean 's.parkAt ≥ w.release' 's.parkAt > w.release'
try "none does not take a jnot" Exec.lean '  | none => false

/-- One turn' '  | none => true

/-- One turn'
try "exact sums, not the book's" Exec.lean 'some (g (x + y))' 'some (x + y)'
try "the lamp read a row lower" Play.lean 'then 33 else 23' 'then 33 else 31'
echo "TEETH $caught of $n wrong descriptions caught"
rm -r "$copy" "$games"
[ $caught = $n ]
