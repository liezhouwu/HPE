"""Run synthetic tests, the smoke experiment and formal Probe Z under one deadline."""
import argparse
import json
import os
import subprocess
import sys
from time import monotonic

from probe_protocol import OUT, PYTHON, write

LIMIT = 480.


def launch():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--resume-smoke', action='store_true', help='Reuse validated smoke and debit its measured runtime')
    cli.add_argument('--refresh', action='store_true', help='Debit prior stages, rerun both heads from the spectra cache')
    cli.add_argument('--workers', type=int, default=8)
    args = cli.parse_args()
    start = monotonic()
    reserved = 0.
    initial_smoke = 0.
    if args.refresh and args.resume_smoke:
        cli.error('Select at most one resume mode')
    if args.refresh:
        budget = json.loads((OUT/'run_timing.json').read_text(encoding='utf8'))
        reserved = budget['total_seconds']
        initial_smoke = budget.get('initial_smoke_seconds', budget['previously_measured_seconds'])
    if args.resume_smoke:
        extraction = json.loads((OUT/'cache/initial_timing.json').read_text(encoding='utf8'))
        smoke = json.loads((OUT/'smoke_summary.json').read_text(encoding='utf8'))
        if extraction['extracted'] != 162 or not smoke['smoke'] or smoke['recordings'] != 162:
            raise ValueError('Incomplete smoke run')
        reserved = initial_smoke = extraction['seconds']+smoke['wall_seconds']
    environment = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                       PYTHONDONTWRITEBYTECODE='1', PYTHONUTF8='1')
    tests = [('test', [OUT/'tests/test_probe_z_invariants.py'])]
    stages = [] if args.resume_smoke else [('smoke', [OUT/'run_probe_z.py', '--smoke', '--workers', args.workers])]
    stages += [('full', [OUT/'run_probe_z.py', '--workers', args.workers])]
    timing = {}
    for name, tokens in tests+stages:
        elapsed = monotonic()-start
        remaining = LIMIT-reserved-elapsed
        print(f'{name} has {remaining:.1f}s remaining in the shared budget', flush=True)
        if remaining <= 0:
            return 124
        try:
            result = subprocess.run([str(PYTHON), '-B', '-u', *map(str, tokens)], timeout=remaining, env=environment)
        except subprocess.TimeoutExpired:
            print(f'{name} exceeded the shared time budget', file=sys.stderr, flush=True)
            return 124
        if result.returncode:
            return result.returncode
        timing[name] = monotonic()-start-elapsed
        print(f'{name} completed in {timing[name]:.2f}s', flush=True)
    budget = dict(limit_seconds=LIMIT, previously_measured_seconds=reserved, stage_seconds=timing,
                  initial_smoke_seconds=initial_smoke or timing.get('smoke', 0.),
                  total_seconds=monotonic()-start+reserved)
    write(OUT/'run_timing.json', lambda f: f.write(json.dumps(budget, indent=2).encode('utf8')))
    remaining = LIMIT-reserved-(monotonic()-start)
    if remaining <= 0:
        return 124
    try:
        report = subprocess.run([str(PYTHON), '-B', '-u', str(OUT/'report_probe_z.py')],
                                timeout=remaining, env=environment)
    except subprocess.TimeoutExpired:
        return 124
    return report.returncode


if __name__ == '__main__':
    sys.exit(launch())
