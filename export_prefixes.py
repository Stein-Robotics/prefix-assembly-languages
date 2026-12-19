"""Export the two fitted vocabularies from trusted local training checkpoints."""
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

source, output = map(Path, sys.argv[1:])
output.mkdir(parents=True, exist_ok=True)
for tag, name in [('ctl_c5', 'controller'), ('mem_m2', 'machine')]:
    raw = torch.load(source / (tag + '.pt'), map_location='cpu', weights_only=True)
    info = {k: raw[k] for k in ('vocab', 'words', 'step', 'arm', 'L') if k in raw}
    (output / (name + '.json')).write_text(json.dumps(info, indent=2) + '\n')
    target = output / (name + '.safetensors')
    save_file({k: v.contiguous() for k, v in raw['P'].items()}, target)
    data = load_file(target)
    assert all(torch.equal(data[k], v) for k, v in raw['P'].items())
    print(name, info['step'], {k: list(v.shape) for k, v in data.items()})
