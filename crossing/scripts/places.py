"""Where the scripts of this folder find things. They can be started from any folder.
ROOT    this folder (crossing/)
ATARI   the folder of the Atari study, which holds the code that runs the model: ../atari as in the repository, or PAL_ATARI=<folder>
WORK    checkpoints and temporary files: work/ in this folder, or PAL_CROSSING_WORK=<folder>"""
import gzip, json, os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
ATARI = Path(os.environ.get('PAL_ATARI') or ROOT.parent / 'atari').expanduser().resolve()
WORK = Path(os.environ.get('PAL_CROSSING_WORK') or ROOT / 'work').expanduser().resolve()


def load(path):
    """a JSON file, or the packed file of the same name with .gz after it"""
    path = Path(path)
    if path.exists(): return json.loads(gzip.decompress(path.read_bytes()) if path.suffix == '.gz' else path.read_bytes())
    return json.loads(gzip.decompress(path.with_name(path.name + '.gz').read_bytes()))


def atari():
    """makes the Atari study's modules importable and works in its folder, because they read their own files by relative path"""
    if not (ATARI / 'scripts/exp310_play.py').exists():
        raise SystemExit(f'This command needs the Atari study beside this folder. Not found: {ATARI}. Clone the whole repository, or set PAL_ATARI.')
    if str(ATARI) not in sys.path:
        sys.path[1:1] = [str(ATARI / 'scripts'), str(ATARI / 'wsp'), str(ATARI)]
    os.chdir(ATARI)
