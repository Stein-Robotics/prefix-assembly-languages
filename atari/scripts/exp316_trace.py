"""exp316: why do some of Python's games with erring eyes go 21 to 1? What stands where, and what the eyes say, in the games named. CPU only, no model. Args: <run> <arm> <seeds joined by ,> <cap>"""
import sys
A0 = sys.argv[1:]
sys.argv = ['x', 'x', 'x', '0', '0', '0', 'fine']
import exp316_forecast as A
from collections import Counter
call, step, log = A.Fine.__call__, A.X.step, []
def see(self, k, kind, xy, rng):
    s, a = call(self, k, kind, xy, rng)
    now[k] = (xy, s, kind)
    return s, a
def move(e, r, slot, cap):
    log.append((r['frames'], slot, dict(now), len(r['events']))); now.clear()
    step(e, r, slot, cap)
now = {}
A.Fine.__call__, A.X.step = see, move
for seed in A0[2].split(','):
    log.clear()
    r = A.one((A0[1], int(seed), int(A0[3]), 0))
    print('GAME', A0[1], seed, r['plus'], r['minus'], r['frames'])
    runs, last = [], None
    for f, slot, n, ev in log:
        p = n.get('pad')
        key = (p and (p[0][1], p[1], p[2]))
        if last and last[0] == key:
            last[2] += 1; last[3][slot] += 1
        else:
            last = [key, f, 1, Counter({slot: 1})]; runs.append(last)
    print('  longest stands of the paddle (true row, read as, kind), from frame, decisions, buttons', [(k, f, c, dict(s)) for k, f, c, s in sorted(runs, key=lambda x: -x[2])[:6]])
    print('  decisions in stands of 30 and more', sum(x[2] for x in runs if x[2] >= 30), 'of', len(log))
print('DONE')
