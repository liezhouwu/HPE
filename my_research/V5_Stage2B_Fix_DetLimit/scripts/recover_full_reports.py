"""Recover DetLimit full reports from complete saved per-clip metrics; no fitting or feature I/O."""
import csv
import json
import math
import os
import re
import sys
from time import perf_counter

sys.dont_write_bytecode=True
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[name]='1'

from core import Boundary, OUT, canonical, inventory, text
from evaluation import METRICS, output, statistics
from model import ARMS, MAIN, PROTO

BASIC = ('normal','gmed_self','output_time_reverse','input_frame_shuffle')
EXTENDED = ('output_half_roll','input_time_reverse','input_half_roll')
CONDITIONS = {**{a:BASIC+(EXTENDED if a in (MAIN,PROTO) else ()) for a in ARMS},'const_sentinel':('normal',)}
SEEDS = (42,43,44)


def saved_rows(path,clips):
    expected={(i,a,c,s) for i in range(len(clips)) for a,conditions in CONDITIONS.items()
              for c in conditions for s in SEEDS}
    rows=[]
    metadata={'clip_index','fold','arm','condition','seed'}
    with canonical(path).open(encoding='utf-8-sig',newline='') as file:
        reader=csv.DictReader(file)
        if set(reader.fieldnames or ()) != metadata|set(METRICS):
            raise ValueError('Unexpected saved metrics CSV schema')
        for row in reader:
            try:
                i,a,c,s=int(row['clip_index']),row['arm'],row['condition'],int(row['seed'])
                key=(i,a,c,s)
                if None in row or key not in expected or row['fold'] != clips[i][0]:
                    raise ValueError(f'duplicate, unexpected clip/arm/seed/condition or incorrect fold: {key}')
                expected.remove(key)
                parsed=dict(clip_index=i,arm=a,condition=c,seed=s,fold=row['fold'])
                for name in METRICS:
                    required=name not in ('proto_entropy_norm','proto_max_weight') or a==PROTO
                    if not required:
                        if row[name]!='':
                            raise ValueError(f'unexpected {name} for {a}')
                        continue
                    x=float(row[name])
                    if not math.isfinite(x):
                        raise ValueError(f'nonfinite {name}')
                    parsed[name]=x
                rows.append(parsed)
            except (TypeError,ValueError) as exc:
                raise ValueError(f'{path.name}:{reader.line_num}: {exc}') from exc
    if expected:
        raise ValueError(f'Saved metrics are incomplete: {len(expected)} rows missing, e.g. {sorted(expected)[:3]}')
    return rows


def main():
    start=perf_counter()
    out=canonical(OUT/'full')
    boundary=Boundary()
    sys.addaudithook(boundary)
    clips=inventory()
    path=out/'full_partial_clip_metrics.csv'
    verdict=out/'full_verdict.txt'
    preserved=out/'full_verdict_initial_error.txt'
    original=canonical(preserved if preserved.exists() else verdict).read_text(encoding='utf-8')
    rows=saved_rows(path,clips)
    persons,summary=output(out,rows,clips,smoke=False)
    statistics(out,persons)
    def read_csv(name):
        with canonical(out/name).open(encoding='utf-8',newline='') as file:
            return list(csv.DictReader(file))
    action=read_csv('loro_per_action.csv')
    holm=read_csv('holm_stats.csv')
    expected_actions=sum(map(len,CONDITIONS.values()))*27*(len(SEEDS)+1)
    if (len(action)!=expected_actions or any(r['n_rows']!='30' for r in action) or
        len(holm)!=22 or any(r['n']!='30' or not r['holm_p'] for r in holm)):
        raise RuntimeError('Recovered action or paired-statistics rows did not pass completeness checks')
    if boundary.packs_read or boundary.opened_mat_count:
        raise RuntimeError('Recovery unexpectedly accessed a data file')
    if not preserved.exists():
        text(preserved,original)
    audit_path=out/'stage2b_fix_audit.txt'
    audit=canonical(audit_path).read_text(encoding='utf-8')
    audit=audit.split('\nReport recovery:',1)[0]
    prot=[dict(group=r['group'],proto_entropy_norm=r['proto_entropy_norm'],proto_max_weight=r['proto_max_weight'])
          for r in summary if r['arm']==PROTO and r['condition']=='normal']
    audit=re.sub(r'^prototype_folds=\[\]$',
                 'prototype_folds=not persisted before the original report failure (no reconstruction attempted)',audit,flags=re.M)
    audit=re.sub(r'^prototype_summary=.*$',lambda _:f'prototype_summary={prot}',audit,flags=re.M)
    text(audit_path,audit.rstrip()+'\nReport recovery: verified complete saved clip/arm/condition/seed grid; no cache reads or training.\n')
    wall=re.search(r'^wall_s=([\d.]+)$',original,re.M)
    report=dict(status='COMPLETE',mode='full',reports_recovered=True,clips=len(clips),
                subjects=len({k[1] for k in clips}),saved_metric_rows=len(rows),per_action_rows=len(action),
                holm_rows=len(holm),opened_mat_count=0,recovery_opened_npz_count=0,
                original_attempt_wall_s=float(wall[1]) if wall else None,recovery_wall_s=perf_counter()-start,
                source=path.name,original_error_log=preserved.name)
    text(verdict,'\n'.join(f'{k}={v}' for k,v in report.items())+'\n')
    print(json.dumps(report,indent=2))
    print(canonical(out/'gate_decision.txt').read_text(encoding='utf-8'))


if __name__=='__main__':
    main()
