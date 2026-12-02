"""Shared controlled protocol; place FedIPR and WatermarkNN in sibling folders."""
import os
import sys
from pathlib import Path

fedipr = Path(os.environ.get('FEDIPR_CONTROLLED_ROOT', Path(__file__).resolve().parent.parent / 'FedIPR')).resolve()
if not (fedipr / 'controlled_compare' / 'cli.py').is_file():
    raise RuntimeError('Missing shared FedIPR/controlled_compare; set FEDIPR_CONTROLLED_ROOT')
sys.path.insert(0, str(fedipr))
from controlled_compare.cli import main

if __name__ == '__main__':
    main('watermarknn')
