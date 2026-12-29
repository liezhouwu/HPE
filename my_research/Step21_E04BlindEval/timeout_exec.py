"""480-second circuit breaker for tests, synthetic runs and candidate-only evaluation."""
import os
from pathlib import Path
import subprocess
import sys

if __name__=='__main__':
    args=sys.argv[1:]
    candidate_eval=args==['eval_e04_final.py','--full','--ours-only']
    if not candidate_eval and (not args or not (args[:2]==['-m','pytest'] or '--smoke' in args) or '--full' in args):
        raise SystemExit('This wrapper does not allow formal training')
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTEST_DISABLE_PLUGIN_AUTOLOAD='1',OPENBLAS_NUM_THREADS='1',
             OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    try:
        p=subprocess.run([sys.executable,'-B','-u',*args],cwd=Path(__file__).resolve().parent,env=env,timeout=480)
    except subprocess.TimeoutExpired:
        raise SystemExit('Step 21 command timed out at 480 s')
    raise SystemExit(p.returncode)

