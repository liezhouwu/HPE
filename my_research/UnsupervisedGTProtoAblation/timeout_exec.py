"""Bound every Codex Python invocation; full training is deliberately user-run."""
import os
from pathlib import Path
import subprocess
import sys

if __name__=='__main__':
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',
             PYTHONDONTWRITEBYTECODE='1',PYTEST_DISABLE_PLUGIN_AUTOLOAD='1',CUBLAS_WORKSPACE_CONFIG=':4096:8')
    try:
        rc=subprocess.run([sys.executable,'-B','-u',*sys.argv[1:]],env=env,cwd=Path(__file__).resolve().parent,timeout=480).returncode
    except subprocess.TimeoutExpired:
        print('P2 execution stopped at the 480-second limit; any completed folds were kept.',file=sys.stderr)
        rc=124
    raise SystemExit(rc)
