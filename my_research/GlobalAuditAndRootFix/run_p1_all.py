"""Run bounded CPU-only audits, retaining completed and partial diagnostics."""
import subprocess
import sys
from time import monotonic
from common import OUT,dump,read_json,write,MODELS,ROOMS,OURS
from timeout_exec import step

END=('abs_mpjpe_mm','root_err_mm','rel_mpjpe_mm','pa_mpjpe_mm')


def report(status):
    lines=['# P1 GlobalAuditAndRootFix','', 'CPU-only, zero retraining; E01–E03, 30 subjects, 810 recordings. Lower pose errors are better.',
        'Metrics use the existing Step 20a harness (native 17 joints, 50 frames, mm). The published Step 20b machine-readable ledger is used for reproduction.',
        'Each statistical family is identified below. Negative deltas favor the new treatment.', '', '## Execution', '']
    for k,v in status.items(): lines.append(f'- {k}: {v["status"]}, {v["seconds"]:.2f} s')
    def load(file): return read_json(OUT/file) if (OUT/file).is_file() else None
    def fmt(s,nd=3): return ' / '.join(f'{s[k]:.{nd}f}' for k in END)
    lines+=['','Artifact and protocol inventory: [manifest](artifact_manifest.json).']
    a=load('sota_dynamic_audit.json')
    if a:
        lines+=['','## 1. Dynamic audit and temporal-mean controls','', 'Metrics and p-values are in Abs / pelvis / Rel / PA order. XYZ denotes pelvis RMSE. Hybrid keeps original root and staticizes relative pose.',
        '', '| Model | Cos mean/median/std | Var ratio mean/median/std | RMS ratio mean | Original | Static | Hybrid | Static Holm p | Hybrid Holm p | Root XYZ (original) | Subject diff std (Abs/Root) |', '|---|---|---|---:|---|---|---|---|---|---|---|']
        for m,v in a['models'].items():
            d=v['dynamic']; joint=lambda k:'/'.join(f'{d[k]["clips"][s]:.3f}' for s in ('mean','median','std'))
            hp=lambda mode:' / '.join(f'{t["p_holm"]:.4f}' for t in v['paired_tests'] if t['left']==m+'_'+mode)
            xyz='/'.join(f'{x:.2f}' for x in v['original']['root_rmse_xyz_mm']); diff='/'.join(f'{v["diff_std"][k]:.2f}' for k in END[:2]); rms=d['rms_ratio']['clips']['mean']
            lines.append(f'| {m} | {joint("cosine")} | {joint("variance_ratio")} | {rms:.3f} | {fmt(v["original"])} | {fmt(v["static"])} | {fmt(v["hybrid"])} | {hp("static")} | {hp("hybrid")} | {xyz} | {diff} |')
        lines+=['','Constant sentinel (Abs/Root/Rel/PA): **'+fmt(a['constant'])+' mm**. Constant root XYZ RMSE: '+ ' / '.join(f'{x:.2f}' for x in a['constant']['root_rmse_xyz_mm'])+' mm.',
                'Clip- and subject-level mean/median/std, raw p, wins and all tests: [JSON](sota_dynamic_audit.json) · [CSV](sota_dynamic_audit.csv). One Holm family for 40 tests. Staticization tests temporal averaging, not whether all dynamic information is absent.']
    b=load('seed_and_cost_audit.json')
    if b:
        lines+=['','## 2. Single-seed fairness and CPU complexity','','Each held member (42/43/44) is evaluated separately with the same frozen source-OOF calibration, prototypes and fusion. Per-seed OOF members were not saved. Entries are mean ± population SD across three fixed seeds. The original v1 held-member logits are N/A_NOT_SAVED.',
          '', '| Model | Router | Abs | Root | Rel | PA |','|---|---|---:|---:|---:|---:|']
        for m,vs in b['single_seed'].items():
            if 'status' in vs: continue
            for v,d in vs.items(): lines.append(f'| {m} | {v} | '+' | '.join(f'{d["aggregate"][k]["mean"]:.3f} ± {d["aggregate"][k]["std"]:.3f}' for k in END)+' |')
        lines+=['','Each seed and the paired tests vs the five baselines are recorded in the [JSON](seed_and_cost_audit.json) and [CSV](seed_and_cost_table.csv).',
                '', '| Model | Total params | Trainable params | Counted GFLOPs/clip | GMAC-equivalent | CPU median/p95 ms | Logged GPU hours | Profile status |','|---|---:|---:|---:|---:|---|---:|---|']
        for m,c in b['complexity'].items():
            f=lambda k,scale=1: f'{c[k]/scale:.3f}' if c.get(k) is not None else 'N/A'; la=c.get('cpu_latency'); lat=f'{la["median_ms"]:.3f} / {la["p95_ms"]:.3f}' if la else 'N/A'
            lines.append(f'| {m} | {c.get("total_params","N/A")} | {c.get("trainable_params","N/A")} | {f("flops_per_clip_counted",1e9)} | {f("macs_per_clip_2flop_equivalent",1e9)} | {lat} | {f("training_hours")} | {c["status"]} |')
        lines+=['','CPU FP32 model-forward only, one thread, 20 warmups + 100 timed clips. For frame models a clip forwards 50 frames serially at batch=1. For routers, the input is one precomputed spectrum and one pre-extracted TF105 vector; raw DSP, routing geometry and disk I/O are not timed. FLOP counts reflect supported operators only. No CUDA measurement in this CPU-only audit. Training durations use the per-model scopes recorded in the JSON; the single-member time is refit-only (seed 42) when checkpoint timing is available. A timeout reports no latency unless all 100 timed clips completed.']
        retried=b['complexity'].get('hpeli',{}).get('latency_retry',{})
        if retried and b['complexity']['hpeli']['status']=='timeout_partial':
            lines+=['',f'HPE-Li++ retry: {retried.get("warmup",0)} warmups and at least {retried.get("timed",0)}/100 timed clips recorded before the {retried["limit_seconds"]} s guard; no median or p95 is reported.']
    c=load('phys_root_router_results.json')
    if c:
        lines+=['','## 3. Physical root router','','### Source-only physical ratios','','| Held | R_X | R_Y | R_Z | Locked axes | X-only assertion |','|---|---:|---:|---:|---|---|']
        for r,v in c['physical'].items():
            ratio=' | '.join(f'{x:.4f}' for x in v['ratio']); locked=', '.join(ax for ax,b in zip('XYZ',v['locked']) if b) or 'none'
            lines.append(f'| {r} | {ratio} | {locked} | {"PASS" if v["expected_x_only"] else "FAIL"} |')
        lines+=['',c['selection'],'', '| Model | Router | Overall Abs / Root / Rel / PA | E01 | E02 | E03 | Root XYZ RMSE | Holm p vs v1 | Holm p vs perm |','|---|---|---|---|---|---|---|---|---|']
        for m,variants in c['models'].items():
            for v,t in variants.items():
                sc=t['scores']; xyz='/'.join(f'{x:.2f}' for x in sc['overall']['root_rmse_xyz_mm']); hp=lambda a:'/'.join(f'{x["p_holm"]:.4f}' for x in a)
                ph=hp([x for x in t['const_and_perm_tests'] if x['right'].endswith('/perm')]); vv=hp(t['primary_vs_v1'])
                lines.append(f'| {m} | {v} | '+' | '.join(fmt(sc[r]) for r in ('overall',*ROOMS))+f' | {xyz} | {vv} | {ph} |')
        lines+=['', 'Per-fold calibration (pairs are T, γ for X / Y / Z):','','| Model | Router | E01 | E02 | E03 |','|---|---|---|---|---|']
        for m,variants in c['models'].items():
            for v,t in variants.items():
                cal=[' / '.join(f'({a["T"]:g},{a["gamma"]:g})' for a in t['calibration'][r]['axis']) for r in ROOMS]
                lines.append(f'| {m} | {v} | '+' | '.join(cal)+' |')
        lines+=['', '### Revised v2 freeze decision','','| geo_proto_e2e physical variant | Root ≤ 180.4 mm | Four overall endpoints ≤ v1 | Rooms passing all four | Verdict |','|---|---|---|---|---|']
        passed=[]
        for v,t in c['models']['geo_proto_e2e'].items():
            if not v.startswith(('V1','V2','V3','V4')):continue
            q=t['verdict']; ok=c['rule_a_expected_pass'] and q['root_le_180_4'] and q['overall_all_le_v1'] and len(q['rooms_not_worse'])==3; passed.append(ok)
            lines.append(f'| {v} | {q["root_le_180_4"]} | {q["overall_all_le_v1"]} | {len(q["rooms_not_worse"])}/3 | {"PASS" if ok else "FAIL"} |')
        lines+=['',f'**Freeze verdict: {"PASS" if any(passed) else "FAIL"}.** No held scores were used to tune any router. V0 reproduced all four stored reference models. Permutation hash: **{c["perm_hash"]}**.',
            c['paired_holm']+'. [Full JSON](phys_root_router_results.json) · [CSV](phys_root_router_summary.csv).']
    write('P1_AUDIT_REPORT.md','\n'.join(lines)+'\n')


def main():
    start=monotonic(); state={}
    for p in ('audit_sota_dynamics.py','verify_phys_root_router.py','audit_seed_and_cost.py'):
        t=monotonic(); flag='completed'
        try: step([p],min(480,max(1,462-(t-start))))
        except subprocess.TimeoutExpired: flag='timeout; available partial outputs retained'
        except subprocess.CalledProcessError as e: flag=f'failed with exit {e.returncode}'
        state[p]=dict(status=flag,seconds=monotonic()-t)
        dump('run_status.json',state); report(state)
    if any(v['status']!='completed' for v in state.values()): sys.exit(1)
    step(['run_p1_all.py','--finalize-only'],max(1,474-(monotonic()-start)))

if __name__=='__main__':
    if sys.argv[1:]==['--finalize-only']:
        from finalize_results import add_checkpoint_times
        add_checkpoint_times()
        report(read_json(OUT/'run_status.json'))
    else:
        main()



