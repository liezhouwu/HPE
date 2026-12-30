"""Stage 0B entry point, including a hard deadline around the complete smoke run."""
import argparse
import importlib
import subprocess
import sys
from pathlib import Path
from time import perf_counter

START=perf_counter()
sys.dont_write_bytecode=True


def execute(mode,requested_device):
    from common import ROOT, guarded_runs, write
    import torch
    guarded_runs()
    sys.path.insert(0,str(ROOT/'tests'))
    torch.set_num_threads(1)
    device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if requested_device=='auto' else requested_device)
    data,verified=importlib.import_module('00_verify_p2_and_cache').verify()
    write(ROOT/'reports'/'p2_cache_verification.json',verified)
    print('Verified frozen P2 Rel / PA / rPA in mm:',verified['rel_pa_rpa_mm'],flush=True)
    importlib.import_module('test_stage0b').run(data,verified)
    train=importlib.import_module('01_train_pure_dyn')
    evaluation=importlib.import_module('02_eval_dyn_chiral_audit')
    smoke=mode=='smoke'
    jobs=train.protocol(data,ROOT/mode/'loro',device,smoke=smoke)
    if not smoke:
        train.protocol(data,ROOT/mode/'loao',device,loao=True)
    report=evaluation.run(data,mode)
    report.update(p2_cache_verification=verified,tests_passed=8,device=str(device),
                  device_name=torch.cuda.get_device_name(device) if device.type=='cuda' else 'CPU')
    if smoke:
        fold_times=[job['folds'][0] for job in jobs]
        loro=sum(f['fit_s']+f['oof_s'] for f in fold_times)*9*40/15
        f=fold_times[-1]
        loao=(f['fit_s']+f['oof_s'])*27*25/15*(15/17)
        report['full_training_estimate_s']={'loro':loro,'pair_loao':loao,'total':loro+loao}
    report['wall_s']=perf_counter()-START
    evaluation.publish(report)
    print(f'Stage 0B {mode} complete in {perf_counter()-START:.2f} s',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',required=True,choices=('smoke','full'))
    parser.add_argument('--device',choices=('auto','cuda','cpu'),default='auto')
    parser.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    args=parser.parse_args()
    if args.mode=='full' or args.worker:
        execute(args.mode,args.device)
        return 0
    try:
        return subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),'--mode','smoke',
                               '--device',args.device,'--worker'],timeout=475).returncode
    except subprocess.TimeoutExpired:
        print('Stage 0B smoke reached its 475 s hard timeout.',file=sys.stderr)
        return 124


if __name__=='__main__':
    raise SystemExit(main())
