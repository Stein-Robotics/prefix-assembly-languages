"""Plays the prompted games again from the recorded buttons and compares each with its record: score, fines, every departure from the kerb with its frame, signal phase and whether the warden saw it. CPU, numpy.
Args: [run]     one game, with its departures printed; without it all games"""
import sys
from collections import Counter
from crossing_env import Crossing, decide, summary
from places import ROOT, load
G = load(ROOT / 'results/crossing-by-hand/games.json')['games']
one = sys.argv[1] if len(sys.argv) > 1 else None
assert one is None or one in {g['run'] for g in G}, 'no such game'
seen = Counter()
for g in G:
    if one not in (None, g['run']): continue
    e = Crossing(g['start'], sticky=0, frames=g['frames'])
    rows = [decide(e, b, 4) for t in g['turns'] for b in t if not e.game_over()]
    turn = [i for i, t in enumerate(g['turns']) for _ in t]
    steps = [dict(turn=turn[v[0] // 4], frame=v[0], phase=v[2], seen=v[3]) for v in e.events if v[1] == 'enter']
    got, r = summary(e, rows), g['record']
    same = steps == r['steps'] and e.game_over() == r['over'] and all(got[k] == r[k] for k in got)
    seen['equal' if same else 'different'] += 1
    if not same: print('DIFFERENT', g['run'])
    if one:
        for s in steps: print(f"departure at frame {s['frame']:3d} on {'green' if s['phase'] == 'walk' else 'red'}, {'seen' if s['seen'] else 'not seen'} by the warden")
        print('score', got['score'], 'fines', got['fines'], 'hits', got['hits'], '| the record is', 'equal' if same else 'DIFFERENT')
print('GAMES', dict(seen))
sys.exit(seen['different'] > 0)
