"""Crossing's .pal files -> Crossing/Programs.lean, through the interpreter's own `parse` (scripts/exp310_page.py, imported read-only). Standard library only.
No arguments. Writes the file beside this one's parent; a row or cell the Lean description does not know stops here or in Lean"""
import hashlib, sys
from pathlib import Path
root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / 'scripts'))
sys.dont_write_bytecode = True
import exp310_page as T
FILES = [('crossingE', 'crossing.pal'), ('crossingPermit', 'crossing-permit.pal')] + [(f'design{d.upper()}', f'designs/{d}.pal') for d in 'abcde']
arg = lambda x: f'(.num ({x}))' if T.number(x) else f'(.cell .{x})'
PLACE = {1: 'right1', 2: 'right2', 3: 'down1', 4: 'down2'}


def row(page, op, a):
    if op == 'set': return f'.set .{a[0]} {arg(a[1])}'
    if op == 'add': return f'.add .{a[0]} {arg(a[1])} {arg(a[2])}'
    if op == 'digit': return f'.digit .{a[0]} .{PLACE[T.PLACE[a[2], a[3]]]}'
    if op == 'save': return f'.save .{a[0]} .{a[1]}'
    if op in ('jpos', 'jnot'): return f'.{op} {arg(a[0])} {page["at"][a[1]]}'
    if op == 'end': return '.done'
    assert op == 'look', op
    r, c = a.index('rows'), a.index('cols')
    assert c - r == 5 and len(a) - c == 5
    return f'.look [{", ".join("." + w for w in a[:r])}] {" ".join(map(arg, a[r + 1:c] + a[c + 1:]))}'


out = ['import Crossing.Exec', '/-! Written by tools/pal2lean.py from the .pal files named below, through `parse` of scripts/exp310_page.py. Do not edit.',
       'The comment beside each row is its number and its text. -/', 'namespace Crossing', '']
for name, file in FILES:
    raw = (root / 'programs' / file).read_bytes()
    page, = T.parse(raw.decode())
    label = {v: k for k, v in page['at'].items()}
    rows = [row(page, op, a) for op, a in page['rows']]
    wide = 60
    out += [f'/-- programs/{file}, sha256 {hashlib.sha256(raw).hexdigest()} -/', f'def {name} : Page where', f'  opens := [{", ".join("." + c for c in page["opens"])}]', '  rows := [']
    out += [f'    {(r + ("," if i + 1 < len(rows) else "")).ljust(wide)} -- {i}  {label[i] + ": " if i in label else ""}{" ".join([op, *a])}' for i, (r, (op, a)) in enumerate(zip(rows, page['rows']))]
    out += ['  ]', '']
out += ['/-- For the replay test. -/', 'def programs : List (String × Page) := [' + ', '.join(f'("{n}", {n})' for n, _ in FILES) + ']', '', 'end Crossing', '']
Path(__file__).resolve().parent.parent.joinpath('Crossing/Programs.lean').write_text('\n'.join(out))
print('written', len(FILES), 'programs')
