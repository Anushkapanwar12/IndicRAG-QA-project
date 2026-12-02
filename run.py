import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'src'))
import runpy
if len(sys.argv)<2 or sys.argv[1] not in ['data','draft','train','experiment','inference']:
    raise SystemExit('Usage: python run.py {data|draft|train|experiment|inference} ...')
module=sys.argv.pop(1); runpy.run_module('indicrag.'+module,run_name='__main__')
