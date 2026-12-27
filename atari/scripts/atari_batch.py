"""Were the readings that came out otherwise than in the games due to the number of pages computed side by side? The decisions of scripts/atari_turn.py written once more in the sizes of play: Freeway 12 at a time (two overlapping lots of its 14), Pong 24 at a time (its 22 and two of them again).
The neighbours in a batch are other decisions of the same game, not the other games' pages of that moment, which were not kept.
GPU, about a minute: python scripts/atari_batch.py mybatch. Out: results/atari/batch.json; turns.json is not touched."""
import sys
sys.path[:0] = ['scripts', '.']
import atari_turn as A
from atari_turn import Z, json, np, torch
full = lambda d: all(d['same'].values())


def pong24(z):
    """atari_turn.pong with the first decisions repeated at the end of the batch until it holds 24"""
    setup, write = Z.set_up, Z.Writer.write

    def set_up(whole=True):
        X = setup(whole)
        pictures = X.pictures
        X.pictures = lambda q, frames: pictures(q, frames + frames[:24 - len(frames)])
        return X

    def more(self, jobs, feats):
        n = len(jobs)
        extra = [dict(j, pix={t: k + 2 * n for t, k in j['pix'].items()}) for j in jobs[:24 - n]]
        assert len(jobs + extra) == 24 and len(feats) == 48
        return write(self, jobs + extra, feats)[:n]
    Z.set_up, Z.Writer.write = set_up, more
    return A.pong(z)['decisions']


if __name__ == '__main__':
    z = np.load(A.OUT / 'turn-input.npz')
    z = {k: z[k] for k in z.files}
    at = sorted((k for k in z if k.startswith('freeway')), key=lambda k: int(k.split('_')[1]))
    first, then = (A.freeway({k: z[k] for k in some})['decisions'] for some in (at[:12], at[-12:]))
    both = {d['decision']: d for d in then} | {d['decision']: d for d in first}          # a decision in both lots counts as in the first
    twice = {d['decision']: d for d in then}
    now = dict(freeway=[both[k] for k in sorted(both)], pong=pong24(z))
    was = json.loads((A.OUT / 'turns.json').read_text())
    for g, rows in now.items():
        old = {d['decision']: d for d in was[g]['decisions']}
        assert set(old) == {d['decision'] for d in rows}
        print('RESULT', g, 'decisions', len(rows), 'agree in full: before', sum(map(full, old.values())), 'now', sum(map(full, rows)), 'both', sum(full(d) and full(old[d['decision']]) for d in rows),
              '| answers as in the log: before', sum(d['same']['reads'] for d in old.values()), 'now', sum(d['same']['reads'] for d in rows), '| button as in the log: before', sum(d['same']['slot'] for d in old.values()), 'now', sum(d['same']['slot'] for d in rows), flush=True)
    print('RESULT freeway decisions in both lots', sum(d['decision'] in twice for d in first), 'with the same answers', sum(d['reads'] == twice[d['decision']]['reads'] for d in first if d['decision'] in twice))
    (A.OUT / 'batch.json').write_text(json.dumps({g: [{k: d[k] for k in ('decision', 'frame', 'same', 'slot')} for d in rows] for g, rows in now.items()}, default=float))
    print('seconds', A.M.took(), 'peak GPU', torch.cuda.max_memory_allocated())
    print('DONE')
