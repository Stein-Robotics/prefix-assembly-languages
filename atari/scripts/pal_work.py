"""Where the older scripts keep checkpoints and temporary files. One setting: PAL_WORK=<folder>; without it, the folder work/ beside scripts/. Nothing goes to the home folder.
Play needs nothing from here. Some older scripts make their empty folders and a one-line README in it when they are imported."""
import os
from pathlib import Path
WORK = Path(os.environ.get('PAL_WORK') or Path(__file__).resolve().parents[1] / 'work').expanduser().resolve()
KEPT, SCRATCH = WORK / 'kept', WORK / 'scratch'
for _d in (KEPT, SCRATCH):
    _d.mkdir(parents=True, exist_ok=True)
