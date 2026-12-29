import os,subprocess,sys
from common import PY,WORK

def step(args,seconds=480):
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTEST_DISABLE_PLUGIN_AUTOLOAD='1')
    return subprocess.run([str(PY),'-B','-u',*args],cwd=WORK,env=env,check=True,timeout=seconds)

if __name__=='__main__': step(sys.argv[1:])
