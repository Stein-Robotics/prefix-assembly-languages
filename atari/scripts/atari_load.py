"""The released prefix vectors, loaded for play: one folder with prefix.safetensors and prefix.json. exp307_machine.machine('step3000'), which all three games call, builds the machine from here.
Set PAL_PREFIX=<folder>. Without it the files are taken from the Hugging Face cache, where `hf download` puts them when it is given no folder of its own (REPO and PART below); nothing is downloaded from here.
Two older scripts open a checkpoint while the machine is built (exp264_run.py the first book, exp271_model.py an early line set). All they take is replaced a moment later by `p` and `head` of the released file
(tested tensor by tensor), so they are given stand-ins here and no file is opened for them."""
import hashlib, json, os
from pathlib import Path
REPO, PART = 'stein-robotics/prefix-assembly-languages', 'atari'     # the released vectors: a repository on Hugging Face and the folder in it
NAMES = ('head', 'p', 'look', 'lm', 'eye', 'vis', 'visp', 'fld')


def folder():
    """PAL_PREFIX, or the downloaded copy in the Hugging Face cache"""
    if os.environ.get('PAL_PREFIX'):
        return Path(os.environ['PAL_PREFIX']).expanduser()
    from huggingface_hub import try_to_load_from_cache
    found = [try_to_load_from_cache(REPO, f'{PART}/{f}') for f in ('prefix.json', 'prefix.safetensors')]
    if not all(isinstance(x, str) for x in found):
        raise SystemExit(f'The prefix vectors are not here. Run: hf download {REPO} --include "{PART}/*"\nor set PAL_PREFIX to the folder that holds prefix.safetensors and prefix.json.')
    return Path(found[0]).parent


def read(folder):
    """-> (tensors, settings), checked against each other"""
    import torch
    from safetensors.torch import load_file
    about, path = json.loads((folder / 'prefix.json').read_text()), folder / 'prefix.safetensors'
    assert hashlib.sha256(path.read_bytes()).hexdigest() == about['file']['sha256'], 'prefix.safetensors is not the file that prefix.json describes'
    z = load_file(path, device='cuda' if torch.cuda.is_available() else 'cpu')      # where the older scripts put a checkpoint
    assert set(z) == set(NAMES) == set(about['tensors']), sorted(z)
    assert all([list(z[k].shape), str(z[k].dtype)] == [t['shape'], t['dtype']] for k, t in about['tensors'].items()), 'a tensor has another shape or type'
    return z, about


def machine():
    import torch
    import exp307_machine as M
    here = folder()
    z, about = read(here)
    real = torch.load

    def stand_in(path, *a, **k):
        name = '/'.join(Path(path).parts[-2:])
        if name == 'exp266/n53d.pt':
            return dict(p=torch.zeros_like(z['head'][:, :, about['counts']['drivers']:]))
        if name == 'exp264/j.pt':
            return dict(p=z['p'], head=z['head'])
        raise FileNotFoundError(f'{path}: play from the released file opens no checkpoint')
    torch.load = stand_in
    try:
        q = M.Two(dict(z, rule=about['rule'], drop=about['drop'], step=about['step'], start=about['start']))
    finally:
        torch.load = real
    have = revision(about['base_model']['name'])
    if have != about['base_model']['revision']:
        print('WARNING: base model revision', have, 'and not', about['base_model']['revision'])
    for k, x in scales(q).items():                                 # worked out from the base model on this computer; the file's values are from a CPU
        far = max(abs(a / b - 1) for a, b in zip(x, about['scales'][k]))
        if far > .05:
            print('WARNING: scale', k, 'differs from the file by', round(100 * far, 1), '%')
    print('PREFIX', here / 'prefix.safetensors', about['file']['sha256'][:12], 'base model', have, flush=True)
    return q


def revision(name):
    """the revision of the base model that exp185_vision.py loads, if it is in the local cache"""
    from huggingface_hub import try_to_load_from_cache
    from exp185_vision import REVISION
    path = try_to_load_from_cache(name, 'config.json', revision=REVISION)
    return Path(path).parent.name if isinstance(path, str) else None


def scales(q):
    """the sizes by which the stored vectors are multiplied; one number a layer for keys, then values"""
    return dict(program=q.m.scale.flatten().tolist(), text=q.ts.flatten().tolist(), encoder=q.vs.flatten().tolist())
