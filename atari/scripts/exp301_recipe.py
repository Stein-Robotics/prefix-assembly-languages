"""exp301: the recipe from nothing. One script that builds today's machine (exp288 `look3000`, exp290 `save3000`) again from the frozen model, stage by stage, on another seed.
Proposal and review: notes/reviews/exp301-recipe-from-nothing.md. Log: notes/log-two-languages.md, exp301. No torch here: every stage is its own proven script, run as a child.

    bash ops/launch.sh e301s3 scripts/exp301_recipe.py 3            # and the same line again each time the unit ends, until the log says ALL DONE (16 holds a launch)
    python3 scripts/exp301_recipe.py 3 print                        # anywhere, no model: the commands of seed 3, stage by stage
    python3 scripts/exp301_recipe.py 1 print                        # seed 1 beside the table of the review: must be the same but for the book, `seed=` and the new arguments
    python3 scripts/exp301_recipe.py 3 show                         # the figures so far beside the old chain's, from results/exp301/s3/state.json
    bash ops/launch.sh e301try scripts/exp301_recipe.py try         # the trial: every stage's OLD command under a trial name, ended at its first progress line (step 50), beside the old log. Nothing is saved
    bash ops/launch.sh e301trytiny scripts/exp301_recipe.py 9 tiny  # the whole driver end to end with 6 steps a stage; every checkpoint under work/scratch/exp301/work (results/*/…s9*.json are written as usual)

One call is ONE hold of the GPU: the next unfinished command of the next unfinished stage, once. The child's output is kept in logs/exp301/<label>/ and shown here; its own RESUME and DONE get the
stage's name in front, so that ops/arcade.sh reads only this script's. State: results/exp301/<label>/state.json (label: s<seed>, try, tiny<seed>).
Other arguments:  from=<stage> again=<letter>   build from that stage on once more under names ending in the letter (label s<seed><letter>), reading the stage before where it lies
                  after=e299,e300               give the hold back at once (exit 1, YIELD) while a unit wsp-e299* or wsp-e300* is active or waiting
                  pass=<stage>                  go on although that stage's stop rule said stop
Names: every file gets s<seed> after its old name (js3, look3000s3); the book is exp295_book.py bd<seed>. Seeds: <seed> where the old chain had 1 (and exp264_run.py had 0), <seed>+1 where it had 2,
10+<seed> and 11+<seed> for the reader. Three settings come from the OLD seed and are used as they are: results/exp286/check.json, results/exp288/rule.json and the namings
results/exp271/naming-*.json, picked on the old `j`. Their tracked copies are in inputs/exp301/ (README there); this script puts them back where the stage scripts read them if they are missing,
and stops if they differ. Two old files are still loaded for their shapes and then overwritten: exp266/n53d.pt and exp264/j.pt (exp271_model.Writer).
Stop rules (the table's last column) are read at a stage's end, `a`'s at step 2,000: the script prints STOP and ends; nothing is judged in a dip."""
import ast, hashlib, json, os, re, shutil, signal, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STAGES = 'book a c g h i j wsee wread joint1 clean beside look look3000 save save3000'.split()
JOINED = STAGES[9:]                                                # from here on the scorecard loads the checkpoint
FOLDER = dict(book='exp295', a='exp264', c='exp264', g='exp264', h='exp264', i='exp264', j='exp264', wsee='exp277', wread='exp277', joint1='exp282', clean='exp284', beside='exp286', look='exp288', look3000='exp288',
              save='exp290', save3000='exp290')
C_LAST = 963                                                       # where the old `c` ended: `trained 963 of 2000` in logs/arcade-e264c-2.log, then never continued
# the commands that made the old chain, word for word from the review's table (scripts/ in front of each)
TABLE = dict(
    book='exp266_book2.py n53d 3000',
    a='exp264_run.py a 3000',
    c='exp264_run.py c 2000 say heavy from=a',
    g='exp264_run.py g 2000 table say heavy busy from=c',
    h='exp264_run.py h 3000 table say heavy busy one even from=g',
    i='exp264_run.py i 3000 table say heavy busy one even far from=h',
    j='exp264_run.py j 3000 table say heavy busy one even far mix from=i',
    wsee='exp277_read.py wsee 5000 11 24 3,6 cut near arm=enc stage=see',
    wread='exp277_read.py wread 4500 12 24 3,6 cut near arm=enc stage=read from=wsee',
    joint1='exp282_joint.py joint1 wread 3000 1',
    clean='exp284_joint.py clean 3000 2 .3',
    beside='exp286_use.py beside beside 1500 1',
    look='exp288_look.py look 1500 1',
    look3000='exp288_look.py look3000 1500 2 look',
    save='exp290_save.py train save 1500 1 ../exp288/look3000',
    save3000='exp290_save.py train save3000 1500 2 save')
OLD_LOG = dict(book='e266n53d', a='e264a', c='e264c', g='e264g', h='e264h', i='e264i', j='e264j', wsee='e281see', wread='e281read', joint1='e282joint', clean='e284clean', beside='e286beside', look=None,
               look3000='e288look', save=None, save3000='e290save')         # logs/arcade-<run>-1.log; `look` and `save` were overwritten by their second halves: their trace is in the checkpoint
# the old chain's figures (the review's table; joint1's 65.4 / 12.9 is exp284's progress at step 0, results/exp284/clean.json) and the least a rebuilt seed may have.
# e301try gave every Pong / Freeway pair of joint1, clean, beside, look and save again with the scorecard on the old checkpoints (results/scorecard/old-*.json)
OLD = dict(
    book={'all facts': 99.30, 'add': 98.79, 'times': 99.75},
    a={'next line in practice at step 2,000': None, 'next line, Pong': 99.69, 'next line, Freeway': 98.9, 'jump taken, Pong': 36.32, 'jump taken, Freeway': 33.88},
    c={'test in practice, last line': 100.0},
    g={'jumps, lowest of four': 99.8, 'operation word, Pong': 89.04, 'operation word, Freeway': 86.95},
    h={'Pong': 82.6, 'Freeway': 49.7}, i={'Pong': 83.9, 'Freeway': 85.2}, j={'Pong': 86.3, 'Freeway': 86.3},
    wsee={'on the thing': 78.1, 'on the thing, unseen pairs': 83.5, 'within 2 pixels': 39.0, 'within 2 pixels, unseen pairs': 36.2},
    wread={'within 2 pixels': 58.6, 'within 2 pixels, unseen pairs': 59.2},
    joint1={'Pong': 65.4, 'Freeway': 12.9, 'reader': 67.1, 'reader, new words': 71.2},
    clean={'Pong': 85.8, 'Freeway': 47.5, 'reader': 76.4, 'reader, new words': 78.2},
    beside={'Pong': 67.9, 'Freeway': 54.6, 'long pages, one picture': 48.1},
    look={'Pong': 85.8, 'Freeway': 77.5, 'readings in long programs': 76.0},          # the scorecard's 146 things (e301try); exp288's own scoring of all 490 gave 73.9
    look3000={'Pong': 93.3, 'Freeway': 84.6, 'readings in long programs': 76.7},
    save={'Pong': 89.2, 'Freeway': 89.6, 'readings in long programs': 76.7, 'save lines': 97.61},
    save3000={'Pong': 97.1, 'Freeway': 95.0, 'readings in long programs': 84.2, 'save lines': 98.71})
RULES = dict(book={'all facts': 98.5}, a={'next line in practice at step 2,000': 50.}, c={'test in practice, last line': 99.}, g={'jumps, lowest of four': 95.}, h={'Pong': 40., 'Freeway': 25.}, i={'Freeway': 60.},
             j={'Pong': 70., 'Freeway': 70.}, wsee={'on the thing': 60.}, wread={'within 2 pixels': 45.}, joint1={'reader': 50., 'Pong': 30.}, clean={'Pong': 65., 'Freeway': 25.}, beside={'long pages, one picture': 30.},
             look={'readings in long programs': 40.}, look3000={'Pong': 83.3, 'Freeway': 74.6}, save={'save lines': 90.}, save3000={'Pong': 87.1, 'Freeway': 85.0})       # the last two rows: the pass mark, 10 under the old machine
INPUTS = {'exp264-cells-pong.json': 'results/exp264/cells-pong.json', 'exp264-cells-freeway.json': 'results/exp264/cells-freeway.json', 'exp271-naming-pong.json': 'results/exp271/naming-pong.json',
          'exp271-naming-freeway.json': 'results/exp271/naming-freeway.json', 'exp286-check.json': 'results/exp286/check.json', 'exp288-rule.json': 'results/exp288/rule.json'}
#         the seventh, exp286-beside.json, is the OLD chain's result (the default of exp288_look.py's beside=); a rebuilt seed reads its own results/exp286/beside<s>.json


def recipe(S, name, tiny=False):
    """the sixteen practice commands of seed S. name(stage) -> the name of its file"""
    n, st = name, (lambda x: '6') if tiny else str
    lines = lambda key, steps, flags, start: ['exp264_run.py', n(key), st(steps), *flags.split(), *([f'from={n(start)}'] if start else []), f'seed={S}', f'book=exp295/{n("book")}']
    was = f'beside=results/exp286/{n("beside")}.json'
    return dict(
        book=['exp295_book.py', n('book'), st(3000)],
        a=['exp301_lines_a.py', n('a'), st(3000), f'seed={S}', f'book=exp295/{n("book")}'],      # exp264_run.py as it stood for the old `a` (4ee1d28): today's does not repeat its practice (the trial)
        c=lines('c', 2000, 'say heavy', 'a') + [f'until={3 if tiny else C_LAST}'],
        g=lines('g', 2000, 'table say heavy busy', 'c'),
        h=lines('h', 3000, 'table say heavy busy one even', 'g'),
        i=lines('i', 3000, 'table say heavy busy one even far', 'h'),
        j=lines('j', 3000, 'table say heavy busy one even far mix', 'i'),
        wsee=['exp277_read.py', n('wsee'), st(5000), str(10 + S), '24', '3,6', 'cut', 'near', 'arm=enc', 'stage=see'],
        wread=['exp277_read.py', n('wread'), st(4500), str(11 + S), '24', '3,6', 'cut', 'near', 'arm=enc', 'stage=read', f'from={n("wsee")}'],
        joint1=['exp282_joint.py', n('joint1'), n('wread'), st(3000), str(S), f'lines={n("j")}'],
        clean=['exp284_joint.py', n('clean'), st(3000), str(S + 1), '.3', 'start=exp282/' + ('joint1' if tiny else n('joint1'))],      # tiny: exp284 insists on a start of 3,000 steps, so the old joint1
        beside=['exp286_use.py', n('beside'), 'beside', st(1500), str(S), f'start=exp284/{n("clean")}'],
        look=['exp288_look.py', n('look'), st(1500), str(S), f'../exp286/{n("beside")}', was],
        look3000=['exp288_look.py', n('look3000'), st(1500), str(S + 1), n('look'), was],
        save=['exp290_save.py', 'train', n('save'), st(1500), str(S), f'../exp288/{n("look3000")}', was],
        save3000=['exp290_save.py', 'train', n('save3000'), st(1500), str(S + 1), n('save'), was])


def scoring(key, name, tiny=False):
    """what is run after a stage's practice (which ends with the stage's own scoring) -> [(label, command)]"""
    n, out = name(key), []
    if key in ('h', 'i', 'j'):
        out.append(('names', ['exp264_names.py', n, *(('2', '2') if tiny else ('96', '8')), f'names-{n}']))
    if key in JOINED:
        out += [(f'card{d}', ['scorecard.py', f'{FOLDER[key]}/{n}', 'try' if tiny else 'fast', f'name={n}' + ('d1' if d else ''), f'draw={d}']) for d in (0, 1)]
    if key in ('save', 'save3000'):
        out.append(('lines', ['exp290_save.py', 'score', n]))
    return out


def as_table(key, cmd, name):
    """a rebuilt command with everything taken out that the review allows to differ -> the words of the table's command, if the recipe is the old one"""
    back = {name(k): k for k in STAGES}
    words = [w for w in cmd if not w.startswith(('seed=', 'book=', 'until=', 'lines=', 'start=', 'beside='))]
    words = ['exp264_run.py' if w == 'exp301_lines_a.py' else back.get(w, w) for w in words]         # stage a runs that round's version of exp264_run.py
    words = [re.sub(r'^(from=|\.\./exp288/)(.+)$', lambda m: m.group(1) + back.get(m.group(2), m.group(2)), w) for w in words]
    return [w for w in words if not w.startswith('../exp286/')]


def show_commands(S, name, tiny):
    cmds, bad = recipe(S, name, tiny), 0
    for k in STAGES:
        print(f'{k:9} scripts/' + ' '.join(cmds[k]))
        for label, c in scoring(k, name, tiny):
            print(f'{"":9}   then scripts/' + ' '.join(c))
        if S == 1 and not tiny:
            same = as_table(k, cmds[k], name) == TABLE[k].split()
            if k == 'book':
                print(f'{"":9}   table:  scripts/{TABLE[k]}    (the book: exp295_book.py bd1 is exp266 n53d with its seeds as arguments)')
            else:
                print(f'{"":9}   table:  scripts/{TABLE[k]}    ' + ('SAME but for ' + ', '.join([w for w in cmds[k] if w.startswith(('seed=', 'book=', 'until=', 'lines=', 'start=', 'beside=', '../exp286/'))] + ['the names']) + (' (exp301_lines_a.py is exp264_run.py at commit 4ee1d28, which `a` ran on)' if k == 'a' else '') if same else 'DIFFERENT'))
                bad += not same
    if S == 1 and not tiny:
        print('PRINT CHECK:', 'every stage gives the table\'s command but for the book, seed= and the new arguments' if not bad else f'{bad} stages DIFFER from the table')
    return bad


# ---- figures and stop rules: plain json, from the result files the stages write
def load(path):
    p = ROOT / path
    return json.loads(p.read_text()) if p.exists() else None


def practice_lines(label, key):
    """exp264_run.py's progress lines of a stage, from this script's own logs -> {step: {kind: share}}"""
    out = {}
    for f in sorted((ROOT / 'logs/exp301' / label).glob(f'{key}-practice-*.log')):
        for m in re.finditer(r'^(\d+) lines to \d+ loss \S+ (\{.*?\}) seconds', f.read_text(errors='replace'), re.M):
            out[int(m.group(1))] = ast.literal_eval(m.group(2))
    return out


def card(n):
    d = load(f'results/scorecard/{n}.json') or load(f'results/scorecard/{n}-try.json')
    if not d:
        return {}
    pc = lambda x: round(100 * sum(x) / len(x), 1) if x else None
    mean = lambda g: round(sum(d[g]['whole']) / len(d[g]['whole']), 1) if d.get(g, {}).get('whole') else None
    out = {'Pong': mean('pong'), 'Freeway': mean('freeway')}
    if d.get('long', {}).get('looks'):
        out['readings in long programs'] = pc([l['off'] <= 2 for l in d['long']['looks'] if l['there']])
    if d.get('alone', {}).get('rows'):
        out['reader alone (scorecard)'] = pc([r['off'] <= 2 for r in d['alone']['rows'] if r.get('there')])
    if d.get('frames', {}).get('looks'):
        out['recorded Pong frames'] = pc([l['off'] <= 2 for l in d['frames']['looks'] if l['there']])
    return out


def figures(key, n, label):
    """-> {figure: value}; a figure that cannot be read is None"""
    pc, f = (lambda x: round(100 * sum(x) / len(x), 1) if x else None), {}
    if key == 'book':
        d = load(f'results/exp295/{n}.json')
        f = {'all facts': d['res']['all']['exact'], 'add': d['res']['add']['exact'], 'times': d['res']['times']['exact']} if d else {'all facts': None}
    elif key in ('a', 'c', 'g'):
        lines, d = practice_lines(label, key), (load(f'results/exp264/{n}.json') or {}).get('res', {})
        if key == 'a':
            f = {'next line in practice at step 2,000': round(100 * lines[2000]['next line'], 1) if 2000 in lines else None}
            f |= {f'{a}, {g.capitalize()}': d[g].get(a) for a in ('next line', 'jump taken') for g in ('pong', 'freeway') if g in d}
        if key == 'c':
            f = {'test in practice, last line': round(100 * lines[max(lines)]['test'], 1) if lines else None, 'last line at step': max(lines) if lines else None}
        if key == 'g':
            js = [d[g].get(a) for g in ('pong', 'freeway') for a in ('jump taken', 'jump not taken') if g in d]
            f = {'jumps, lowest of four': min(js) if len(js) == 4 and None not in js else None} | {f'operation word, {g.capitalize()}': d[g].get('op') for g in ('pong', 'freeway') if g in d}
    elif key in ('h', 'i', 'j'):
        d = load(f'results/exp264/names-{n}.json')
        f = {g.capitalize(): round(100 * sum(sum(x[2]) for x in d['games'][g]) / sum(len(x[2]) for x in d['games'][g]), 1) if d else None for g in ('pong', 'freeway')}
    elif key in ('wsee', 'wread'):
        d = (load(f'results/exp277/{n}.json') or {}).get('rows', {})
        for t, tail in (('practised', ''), ('unseen', ', unseen pairs')):      # exp277_read.py's own last lines
            there = [r for r in d.get(t, []) if r[0]]
            f['on the thing' + tail] = pc([bool(r[1] and r[2] <= r[4] / 2 + 1 and r[3] <= r[5] / 2 + 1) for r in there])
            f['within 2 pixels' + tail] = pc([(max(r[2:4]) if r[1] else 99) <= 2 for r in there])
    else:
        f = card(n)
        f |= {k + ', other draw': v for k, v in card(n + 'd1').items() if k in ('Pong', 'Freeway', 'readings in long programs')}
        for k in ('Pong', 'Freeway'):
            f.setdefault(k, None)
        if key in ('joint1', 'clean'):
            d = (load(f'results/{FOLDER[key]}/{n}.json') or {}).get('after', {})
            f |= {'reader': round(d['practised words']['within 2'], 1) if d else None, 'reader, new words': round(d['new words']['within 2'], 1) if d else None}
        if key == 'beside':
            d = load(f'results/exp286/{n}.json') or {}
            f['long pages, one picture'] = pc([r['ok'] for k, v in d.items() if k.startswith('one picture') and 'past' not in k for r in v if r['there']])
        if key in ('look', 'look3000', 'save', 'save3000'):
            f.setdefault('readings in long programs', None)
        if key in ('save', 'save3000'):
            d = load(f'results/exp290/{n}-saves.json')
            f['save lines'] = d['saves']['right'] if d else None
    return f


def judge(key, f):
    """-> the reasons to stop, [] if none"""
    return [f'{k} is {f.get(k)}, under {low}' if f.get(k) is not None else f'{k} could not be read' for k, low in RULES[key].items() if f.get(k) is None or f[k] < low]


def line_of(key, f):
    return f'SCORE {key:9} ' + ', '.join(f'{k} {v}' + (f' (old {OLD[key][k]})' if OLD[key].get(k) is not None else '') for k, v in f.items())


# ---- one hold
CHILD = [None]


def stop_child(*_):
    p = CHILD[0]
    if p and p.poll() is None:
        try:
            os.killpg(p.pid, signal.SIGTERM)
            p.wait(15)
        except Exception:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except Exception:
                pass
    if _:                                                          # the launcher's timeout ended this hold: the child must not go on without the GPU lock
        print('FAILED: this hold was ended from outside; the child was stopped', flush=True)
        sys.exit(1)


def hold(tag, cmd, log, env=None, until=None, limit=None):
    """run one command once -> (how it ended: DONE, RESUME, CUT or FAILED, its lines). until: a pattern; the child is stopped at the first line that fits. limit: seconds"""
    log.parent.mkdir(parents=True, exist_ok=True)
    print(f'HOLD {tag}: scripts/' + ' '.join(cmd), flush=True)
    t0, lines, end = time.time(), [], None
    with open(log, 'w') as keep:
        p = CHILD[0] = subprocess.Popen([sys.executable, '-u', str(ROOT / 'scripts' / cmd[0]), *cmd[1:]], cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace', start_new_session=True)
        if limit:
            signal.signal(signal.SIGALRM, lambda *_: os.killpg(p.pid, signal.SIGTERM))
            signal.alarm(limit)
        for line in p.stdout:
            keep.write(line); keep.flush()
            line = line.rstrip('\n')
            lines.append(line)
            word = line.strip()
            print(f'{tag}: {word}' if word in ('DONE', 'RESUME', 'FAILED') else line.split('\r')[-1][:600], flush=True)
            if word in ('DONE', 'RESUME'):
                end = word
            if until and end is None and re.search(until, line):
                end = 'CUT'
                stop_child()
        signal.alarm(0)
        code = p.wait()
    CHILD[0] = None
    if end is None or (end != 'CUT' and code):
        end = 'FAILED'
    print(f'HOLD {tag} ended {end} after {round(time.time() - t0)} s (exit {code})', flush=True)
    return end, lines


def others(prefixes):
    """our own project's units that are active or waiting, by the start of their names"""
    pats = [f'wsp-{p}*' for p in prefixes]
    out = subprocess.run(['systemctl', '--user', 'list-units', '--no-legend', '--plain', '--state=active,activating', *pats], capture_output=True, text=True).stdout
    return [l.split()[0] for l in out.splitlines() if l.strip()]


def inputs_in_place():
    want = {l.split()[1]: l.split()[0] for l in (ROOT / 'inputs/exp301/SHA256').read_text().splitlines()} if (ROOT / 'inputs/exp301/SHA256').exists() else {}
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    for flat, where in INPUTS.items():
        src, dst = ROOT / 'inputs/exp301' / flat, ROOT / where
        assert src.exists() and sha(src) == want.get(flat), f'inputs/exp301/{flat} is missing here or not the tracked file'
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
            print('INPUT put back:', where)
        assert sha(dst) == want[flat], f'{where} is not the file the old chain used (inputs/exp301/{flat}); nothing was changed'
    print('inputs:', len(INPUTS), 'files in place and equal to inputs/exp301', flush=True)


def scratch_home():
    """tiny runs: every checkpoint under work/scratch/exp301/work. The three old files a tiny chain reads are linked, not copied"""
    from pal_work import KEPT, SCRATCH
    real, home = KEPT, SCRATCH / 'exp301/work'
    for d in ('exp264', 'exp266', 'exp282'):
        (home / 'kept' / d).mkdir(parents=True, exist_ok=True)
    for f in ('exp266/n53d.pt', 'exp264/j.pt', 'exp282/joint1.pt'):
        if not (home / 'kept' / f).exists():
            (home / 'kept' / f).symlink_to(real / f)
    return dict(os.environ, PAL_WORK=str(home))


def numbers(line):
    return [float(x) for x in re.findall(r'(?<![\w.])-?\d+(?:\.\d+)?', re.split(r' seconds ', line)[0])]


def compare(new, old):
    a, b = numbers(new), numbers(old)
    da, db = (re.search(r'\{.*\}', x) for x in (new, old))
    if da and db:                                                  # exp264_run.py: the loss and the kinds both lines have (later versions print more kinds)
        da, db = ast.literal_eval(da.group()), ast.literal_eval(db.group())
        a, b = (numbers(x.split('{')[0]) + [d[k] for k in da if k in db] for x, d in ((new, da), (old, db)))
    if len(a) != len(b):
        return f'DIFFERENT FORM ({len(a)} numbers against {len(b)})'
    off = [(abs(x - y), x, y) for x, y in zip(a, b) if x != y]
    if not off:
        return f'SAME, all {len(a)} numbers'
    d, x, y = max(off)
    near = all(abs(x - y) <= max(.005, .02 * abs(y)) for _, x, y in off)
    return f'{"NEAR" if near else "DIFFERS"}: {len(off)} of {len(a)} numbers differ, most {round(d, 4)} (new {x}, old {y})'


def trial(state, save, out):
    """each stage's old command under a trial name, ended at its first progress line; then the scorecard on five old checkpoints"""
    jobs = [('book', ['exp295_book.py', 'trybd1', '3000'], r'^100 loss ')]
    for k in STAGES[1:]:
        w = TABLE[k].split()
        w[2 if w[1] == 'train' else 1] = 't301' + k
        jobs.append((k, w, r'^50 '))
    cards = [(k, ['scorecard.py', f'{FOLDER[k]}/{k}', 'fast', f'name=old-{k}', 'draw=0']) for k in ('joint1', 'clean', 'beside', 'look', 'save')]
    extra = [('a as it stood', ['exp301_lines_a.py', 't301a2', '3000'], r'^50 ')]      # added after today's exp264_run.py did not repeat `a`: that round's version from git
    total = len(jobs) + len(cards) + len(extra)
    t0 = time.time()
    while True:                                                    # several short jobs in one hold, none begun after two minutes: 21 jobs must fit the launcher's 16 holds
        at, rows = state.setdefault('at', 0), state.setdefault('rows', {})
        if at < len(jobs) or len(jobs) + len(cards) <= at < total:
            k, cmd, pat = jobs[at] if at < len(jobs) else extra[at - len(jobs) - len(cards)]
            src = k.split()[0]
            assert k != 'book' or not (__import__('pal_work').SCRATCH / 'exp295/bd1.pt').exists(), 'a trial book bd1 lies in work/scratch/exp295: it would be continued, not begun'
            end, lines = hold(f'try {k}', cmd, out / f'{k.replace(" ", "-")}.log', until=pat, limit=330)
            new = next((l for l in lines if re.search(pat, l)), None)
            row = rows[k] = dict(command=' '.join(cmd), ended=end, new=new, old=None, old_from=None)
            if OLD_LOG[src]:
                f = ROOT / f'logs/arcade-{OLD_LOG[src]}-1.log'
                row['old'], row['old_from'] = next((l for l in f.read_text(errors='replace').splitlines() if re.search(pat, l)), None) if f.exists() else None, f'logs/arcade-{OLD_LOG[src]}-1.log'
            if k in ('look', 'save', 'look3000', 'save3000'):          # the trace in the old checkpoint; for the second halves it is a check of the method against the log
                _, t = hold(f'try {k}, trace', ['exp301_trace.py', f'{FOLDER[k]}/{k}', '50'], out / f'{k}-trace.log', env=dict(os.environ, CUDA_VISIBLE_DEVICES=''))
                row['trace'] = next((l for l in t if re.search(pat, l)), None)
                if not row['old']:
                    row['old'], row['old_from'] = row['trace'], f'the trace kept in {FOLDER[k]}/{k}.pt'
                elif row['trace']:
                    row['trace against the old log'] = compare(row['trace'], row['old'])
            row['verdict'] = compare(new, row['old']) if new and row['old'] else 'NOT COMPARED: ' + ('no progress line from today\'s script' if not new else 'no old line')
            for a in ('new', 'old'):
                print(f'TRIAL {k:9} {a}: {row[a]}')
            print(f'TRIAL {k:9} verdict: {row["verdict"]}   (old: {row["old_from"]})' + (f' | trace against the old log: {row["trace against the old log"]}' if 'trace against the old log' in row else ''), flush=True)
            state['at'] = at + 1
        elif at < total:
            k, cmd = cards[at - len(jobs)]
            end, lines = hold(f'try card {k}', cmd, out / f'card-{k}-{state.setdefault("holds", {}).setdefault(k, 0)}.log')
            state['holds'][k] += 1
            if end == 'FAILED':
                rows[f'card {k}'] = dict(command=' '.join(cmd), ended=end, last=lines[-3:])
                print(f'TRIAL card {k}: the scorecard did not load or score it; the stage\'s own progress line stands for this row')
                state['at'] = at + 1
            elif end == 'DONE':
                f = card(f'old-{k}')
                rows[f'card {k}'] = dict(command=' '.join(cmd), ended=end, figures=f, table={a: OLD[k][a] for a in ('Pong', 'Freeway')})
                print(f'TRIAL card {k}: Pong / Freeway {f.get("Pong")} / {f.get("Freeway")}, the table has {OLD[k]["Pong"]} / {OLD[k]["Freeway"]} | {f}')
                state['at'] = at + 1
        save()
        if state['at'] == at or state['at'] >= total or time.time() - t0 > 120:
            break
    save()
    if state['at'] < total:
        print('RESUME')
        return
    for k, r in rows.items():                                      # verdicts worked out again: the comparison was mended while the trial ran
        print(f'TRIAL {k:14} {compare(r["new"], r["old"]) if r.get("new") and r.get("old") else r.get("verdict") or r.get("figures") or r.get("ended")}')
    print('ALL DONE'); print('DONE')


def main():
    a = sys.argv[1:]
    opt = {x.split('=')[0]: x.split('=', 1)[1] for x in a if '=' in x}
    flags = [x for x in a if '=' not in x]
    signal.signal(signal.SIGTERM, stop_child)
    if flags[:1] == ['try']:
        label, S, tiny = 'try', None, False
    else:
        S, tiny = int(flags[0]), 'tiny' in flags
        again, first = opt.get('again', ''), opt.get('from', STAGES[0])
        assert first in STAGES and (not again or first != 'book') and bool(again) == ('from' in opt), 'from=<stage> again=<letter> go together; the book cannot be built again under another name'
        label = ('tiny' if tiny else 's') + f'{S}{again}'
        name = lambda k: f'bd{S}' if k == 'book' else f'{k}s{S}' + (again if STAGES.index(k) >= STAGES.index(first) else '')
    out, logs = ROOT / 'results/exp301' / label, ROOT / 'logs/exp301' / label
    path = out / 'state.json'
    state = json.loads(path.read_text()) if path.exists() else {}
    if 'print' in flags:
        sys.exit(1 if show_commands(S, name, tiny) else 0)
    if 'show' in flags:
        for k in STAGES:
            if k in state.get('scores', {}):
                print(line_of(k, state['scores'][k]))
        print('stopped:', state.get('stopped'), '| next:', STAGES[state['stage']] if state.get('stage', 0) < len(STAGES) else 'nothing, all done', '| GPU seconds so far', round(state.get('seconds', 0)))
        return
    out.mkdir(parents=True, exist_ok=True)
    save = lambda: (path.with_suffix('.tmp').write_text(json.dumps(state, indent=1)), path.with_suffix('.tmp').replace(path))
    busy = others(opt['after'].split(',')) if 'after' in opt else []
    if busy:
        print('YIELD: active or waiting:', ' '.join(busy), '| nothing was run; launch again when they are gone', flush=True)
        sys.exit(1)
    inputs_in_place()
    if label == 'try':
        return trial(state, save, logs)
    env = scratch_home() if tiny else None
    cmds = recipe(S, name, tiny)
    at = state.setdefault('stage', STAGES.index(first))
    state.setdefault('step', 0); state.setdefault('scores', {}); state.setdefault('holds', {}); state.setdefault('commands', {})
    if state.get('stopped') and opt.get('pass') == state['stopped']['stage']:
        print('PASSED by hand:', state['stopped'])
        state.setdefault('passed', []).append(state.pop('stopped'))        # the stage's rule is not read again; the build goes on where it stood
    if state.get('stopped'):
        print('STOP', state['stopped']['stage'] + ':', '; '.join(state['stopped']['why']), '| to go on all the same: pass=' + state['stopped']['stage'], flush=True)
        sys.exit(1)
    if at >= len(STAGES):
        print('ALL DONE'); print('DONE')
        return
    key = STAGES[at]
    steps = [('practice', cmds[key])] + scoring(key, name, tiny)
    what, cmd = steps[state['step']]
    n = state['holds'][f'{key}-{what}'] = state['holds'].get(f'{key}-{what}', 0) + 1
    state['commands'][f'{key}-{what}'] = 'scripts/' + ' '.join(cmd)
    print(f'STAGE {key} ({at + 1} of {len(STAGES)}), {what}, hold {n}, label {label}', flush=True)
    t0 = time.time()
    end, lines = hold(f'{key} {what}', cmd, logs / f'{key}-{what}-{n:02d}.log', env=env)
    state['seconds'] = state.get('seconds', 0) + time.time() - t0
    if end == 'FAILED':
        save()
        print(f'FAILED: {key} {what}; see logs/exp301/{label}/{key}-{what}-{n:02d}.log. The same launch line tries this command again', flush=True)
        sys.exit(1)
    if end == 'DONE':
        state['step'] += 1
    why, free = [], tiny or key in [x['stage'] for x in state.get('passed', [])]
    if key == 'a' and not free:                                    # read at step 2,000, not at the end
        f = figures(key, name(key), label)
        if f['next line in practice at step 2,000'] is not None:
            why = judge(key, f)
    if state['step'] == len(steps):
        f = state['scores'][key] = figures(key, name(key), label)
        print(line_of(key, f), flush=True)
        why = [] if free else judge(key, f)
        state['stage'], state['step'] = at + 1, 0
    if why:
        state['stopped'] = dict(stage=key, why=why)
        save()
        print('STOP', key + ':', '; '.join(why), '| nothing more is run for this seed. To go on all the same: pass=' + key, flush=True)
        sys.exit(1)
    save()
    if state['stage'] >= len(STAGES):
        for k in STAGES:
            print(line_of(k, state['scores'].get(k, {})))
        print('GPU seconds in holds', round(state['seconds']))
        print('ALL DONE'); print('DONE')
    else:
        print('RESUME')


if __name__ == '__main__':
    main()
