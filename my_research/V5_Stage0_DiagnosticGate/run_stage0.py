"""Run preflight and feasible Stage 0 diagnostics within a single hard timeout."""
import importlib
import subprocess
import sys
from pathlib import Path
from time import perf_counter

sys.dont_write_bytecode=True


def execute():
    from common import ROOT, assets, guarded_runs, write
    t=perf_counter()
    guarded_runs()
    sys.path.insert(0,str(ROOT/'tests'))
    data=assets.scan_cache()[1]
    importlib.import_module('test_stage0').run(data)
    importlib.import_module('01_run_d2_joint_chiral_probe').run(data)
    importlib.import_module('02_run_d3_strong_baselines').run(data)
    d1=importlib.import_module('03_run_d1_p2_univariate').archive(data,'smoke')
    print(d1['status'],flush=True)
    write('run_status.json',dict(wall_s=perf_counter()-t,opened_mat_count=0,d1_status=d1['status'],d2_status='COMPLETE_WITH_MIRROR_GATE_UNAVAILABLE',d3_status='COMPLETE'))

if __name__=='__main__':
    if '--worker' in sys.argv:
        execute()
    else:
        try:
            result=subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),'--worker'],timeout=450)
        except subprocess.TimeoutExpired:
            print('Stage 0 hard execution limit reached',file=sys.stderr)
            raise SystemExit(124)
        raise SystemExit(result.returncode)
