"""Run the released controller or addition program from the repository root."""
import argparse
import json
import os
from pathlib import Path
import sys

from safetensors.torch import load_file

parser = argparse.ArgumentParser()
parser.add_argument('language', choices=['controller', 'machine'])
parser.add_argument('--prefixes', type=Path, default=Path('../huggingface'))
parser.add_argument('--reverse', action='store_true')
parser.add_argument('--cpu', action='store_true')
args = parser.parse_args()
if args.reverse and args.language != 'controller':
    parser.error('--reverse applies to the controller')
root = args.prefixes / args.language
info = json.loads(root.with_suffix('.json').read_text())
weights = load_file(root.with_suffix('.safetensors'))
# Original experiment modules read configuration at import time.
sys.argv = [sys.argv[0], 'L=32', 'nohold']
if args.cpu:
    sys.argv.append('cpu')
os.environ['HF_HUB_OFFLINE'] = '1'
sys.path.insert(0, str(Path(__file__).resolve().parent / 'scripts'))
import exp163_rom as machine

def restore(table, vocab):
    assert info['vocab'] == vocab and weights.keys() == table.P.keys()
    for k, v in weights.items():
        assert v.shape == table.P[k].shape
        table.P[k] = v.to(table.dev)

if args.language == 'controller':
    import exp181_control as ctl
    ctl.R, ctl.sk = machine, machine.sk
    cx = machine.Ctx()
    ctl.TOK[0] = cx.tok
    ctl.pick_words(cx.tok)
    assert info['words'] == [ctl.AW, ctl.SW, ctl.XW]
    space = ctl.make_space(cx)
    table = ctl.Table(cx.NL, '')
    restore(table, ctl.VOCAB)
    program = ctl.compile_pd(150, 12, sign=-1 if args.reverse else 1)
    cell = (3, 2)
    case = dict(tb=program, cell=cell, pre=[], rl=ctl.rules_of(program))
    print(*ctl.step_lines(program, cell)[0], sep='\n')
    result = ctl.run_steps(cx, space, table, [case])[0]
    print(result['rule'], result['actl'], sep='\n')
    assert result['x'] == program[cell]
else:
    import exp165_mem as mem
    machine.SMALL = False  # Keep full generation lengths on CPU as well.
    cx = machine.Ctx()
    space = machine.Space(cx.reader, cx.tok, machine.NTOK)
    table = machine.Rom(cx.NL, 'B', '')
    restore(table, machine.VOCAB)
    program = mem.build('add2', 'add', mem.ADD, *mem.g_add(2), 1)
    print(mem.ADD)
    state = mem.run_set(cx, space, table, [(program, program['cases'][0])], 8)[0]
    print(*state['lines'], sep='\n')
    digits = [state['regs']['s' + str(i)] for i in (2, 1, 0)]
    print('99 + 1 =', ''.join(map(str, digits)))
    assert state['halt'] and digits == [1, 0, 0]
