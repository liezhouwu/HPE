"""Exact Step 20a/20b metric contract plus paired statistics."""
import csv
import importlib.util
import io
from common import *

spec=importlib.util.spec_from_file_location('p1_eval',guard(V1/'eval_harness.py'))
eval_harness=importlib.util.module_from_spec(spec); spec.loader.exec_module(eval_harness)
ENDPOINTS=eval_harness.ENDPOINTS
summarize=eval_harness.summarize


def check(observed,expected,label):
    diffs={k:float(observed[k]-expected[k]) for k in ENDPOINTS}
    if max(map(abs,diffs.values()))>=.05: raise AssertionError(f'{label}: {diffs}')
    return diffs


def constant():
    with archive(V1/'ours_E01_E03_pred.npz') as z:
        check_keys(z['keys'],KEYS); assert z['version'].item()=='frozen-dual-head-v1'
        arr=z['const_pred_abs']
    assert arr.shape==(810,50,17,3) and np.isfinite(arr).all()
    return arr


def sentinel(y):
    target=dict(zip(ENDPOINTS,(227.957,183.267,115.357,102.716)))
    s=summarize(constant(),y,KEYS)[0]; check(s['overall'],target,'constant sentinel'); return s


def baselines():
    for m in MODELS:
        a=[]
        for r in ROOMS:
            _,_,h=fold(r)
            with archive(baseline_path(m,r)) as z:
                check_keys(z['keys'],KEYS[h]); np.testing.assert_array_equal(z['target_frames'],FRAMES)
                assert z['model'].item()==m and not z['smoke'].item() and z['seed'].item()==42
                assert z['version'].item()=='baseline-loro-v1' and z['mode'].item()=='native_abs'
                p=z['pred']; assert p.shape==(270,50,17,3) and np.isfinite(p).all(); a.append(p)
        yield m,np.concatenate(a)


def tests(scores,pairs):
    out=eval_harness.paired_holm_tests(scores,pairs,seed=42,draws=10_000)
    for t in out:
        k=t['metric']; a,b=[scores[t[v]]['by_subject'] for v in ('left','right')]
        assert t['subjects']==30 and set(a)==set(b)==set(PERSON)
        t['wins']=sum(a[s][k]<b[s][k]-1e-12 for s in a)
    return out


def permutation():
    p=np.random.default_rng(42).permutation(270)
    assert not np.array_equal(p,np.arange(270)); h=int((np.arange(1,271)*(p+1)).sum()); assert h==4923349
    return p,h


def csv_out(name,rows):
    buf=io.StringIO(); fields=list(dict.fromkeys(k for r in rows for k in r)); w=csv.DictWriter(buf,fieldnames=fields,lineterminator='\n'); w.writeheader(); w.writerows(rows); write(name,buf.getvalue())

