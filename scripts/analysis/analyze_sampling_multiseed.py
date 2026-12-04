"""Audit terminal FNO metrics, aggregate paired seeds and diagnose ours without training."""
import argparse,csv,json,hashlib,statistics,math
from pathlib import Path

BASELINES=['random','power','lcmd','physics_pre','low_rank','peaks','ogas']
KEYS=['MAE','MSE','Relative L2','Correlation']
LOCKED_KEYS=[
    'mean_bounded_vrmse',
    'median_bounded_vrmse',
    'mean_r2_pos',
    'fit_pass_count',
    'fit_pass_rate',
    'safe_sample_channel_rel_l2',
    'MAE',
    'RMSE',
    'six_group_accuracy',
    'division_count_mae',
]
ALL_SUMMARY_KEYS=LOCKED_KEYS+['MSE','Relative L2','Correlation']

def extract_metric(cohort_vals, key):
    for section in ('core_metrics', 'trajectory_metrics', 'pattern_metrics', 'all_39_vars'):
        block = cohort_vals.get(section)
        if isinstance(block, dict) and key in block and block[key] is not None:
            val = float(block[key])
            return val if math.isfinite(val) else None
    if key == 'RMSE':
        mse = extract_metric(cohort_vals, 'MSE')
        return math.sqrt(max(mse, 0.0)) if mse is not None else None
    if key in cohort_vals and isinstance(cohort_vals[key], (int, float)):
        val = float(cohort_vals[key])
        return val if math.isfinite(val) else None
    return None

def flatten(x,prefix=''):
    if isinstance(x,dict):
        return {k:v for a,b in x.items() for k,v in flatten(b,f'{prefix}.{a}' if prefix else a).items()}
    return {prefix:json.dumps(x,ensure_ascii=False) if isinstance(x,list) else x}

def csvout(p,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with p.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fields);w.writeheader();w.writerows(rows)

def _fmt_mean_std(row, key, *, pct=False, digits=4):
    mean = row.get(key + '_mean')
    std = row.get(key + '_std')
    if mean is None:
        return '-'
    scale = 100.0 if pct else 1.0
    suffix = '%' if pct else ''
    if std is None:
        return f'{mean*scale:.{digits}f}{suffix}'
    return f'{mean*scale:.{digits}f} ± {std*scale:.{digits}f}{suffix}'

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    records=[];flat=[];samples=[];diagnostics=[]
    for p in sorted((a.root/'fno').glob('*/*/*/seed_*/eval/global_metrics_denorm.json')):
        d=p.parent.parent;pool,method,profile,seed=d.relative_to(a.root/'fno').parts
        v=json.loads(p.read_text());c=json.loads((d/'config.json').read_text());comp=d/'_state/completion.json'
        if (d/'completion.json').is_file():comp=d/'completion.json'
        done=json.loads(comp.read_text()) if comp.exists() else {}
        identity=dict(pool=pool,method=method,profile=profile,seed=int(seed[5:]),directory=str(d),metrics_file=str(p))
        assert v['real_mutants']['count']==126
        for cohort in ('real_mutants','synth_test','cross_pool_test'):
            vals=v[cohort]
            assert all(math.isfinite(vals['all_39_vars'][k]) for k in KEYS)
            flat.append(dict(**identity,cohort=cohort,**flatten(vals)))
        r=dict(**identity,round=v.get('round'),train_samples=v.get('train_samples'),metrics=v,
            sha256=hashlib.sha256(p.read_bytes()).hexdigest(),training=c.get('training'),
            completion={k:x for k,x in done.items() if not isinstance(x,(dict,list))},
            workflow=c.get('workflow','round_pool'),config=c)
        records.append(r)
        sample=d/'eval/per_mutant_metrics.csv'
        if sample.exists():
            with sample.open(encoding='utf-8-sig',newline='') as f:
                samples.extend(dict(**identity,**x) for x in csv.DictReader(f))
        for sp in sorted(d.rglob('selection.json')):
            sv=json.loads(sp.read_text());diag=sv.get('diagnostics',{})
            diagnostics.append({**identity,'selection':str(sp),'selection_seconds':sv.get('selection_seconds'),
                **{('diagnostic_'+k):x for k,x in diag.items() if isinstance(x,(str,int,float,bool))}})
    csvout(a.output/'all_final_metrics.csv',flat);csvout(a.output/'per_mutant_metrics.csv',samples);csvout(a.output/'selection_diagnostics.csv',diagnostics)
    # Export original nested metrics, configurations and hashes for exact traceability.
    (a.output/'inventory.json').write_text(json.dumps(records,ensure_ascii=False,indent=2))
    aggregates=[]
    for pool in ('mutation','lhs'):
        for method in sorted({r['method'] for r in records if r['pool']==pool}):
            group=[r for r in records if r['pool']==pool and r['method']==method]
            assert len({r['seed'] for r in group})==len(group),'Multiple profiles require explicit stratification'
            for cohort in ('real_mutants','synth_test','cross_pool_test'):
                item=dict(pool=pool,method=method,cohort=cohort,n=len(group),seeds=','.join(str(r['seed']) for r in group))
                for k in ALL_SUMMARY_KEYS:
                    xs=[extract_metric(r['metrics'][cohort], k) for r in group]
                    xs=[x for x in xs if x is not None]
                    item[k+'_mean']=statistics.mean(xs) if xs else None
                    item[k+'_std']=statistics.stdev(xs) if len(xs)>1 else None
                aggregates.append(item)
    csvout(a.output/'mean_std.csv',aggregates)
    # Paired mutant comparisons at seed42 only: no unseen-seed extrapolation for ours.
    pairs=[]
    for pool in ('mutation','lhs'):
        power_ref = next((m for m in ('power_continual_rounds','power_continual','power')
                          if any(r['pool']==pool and r['method']==m and r['seed']==42 for r in samples)), 'power')
        power={r['mutant_name']:r for r in samples if r['pool']==pool and r['method']==power_ref and r['seed']==42}
        for method in sorted({r['method'] for r in samples if r['method'].startswith('ours_')}):
            ours=[r for r in samples if r['pool']==pool and r['method']==method and r['seed']==42]
            for r in ours:
                b=power.get(r['mutant_name'])
                if b:
                    pair_keys = [k for k in ('bounded_vrmse','MAE','MSE','rel_l2') if k in r and k in b]
                    pairs.append(dict(pool=pool,method=method,reference=power_ref,mutant_name=r['mutant_name'],pattern_group=r.get('pattern_group'),
                        **{k+'_ours':float(r[k]) for k in pair_keys},
                        **{k+'_power':float(b[k]) for k in pair_keys},
                        **{k+'_delta':float(r[k])-float(b[k]) for k in pair_keys}))
    csvout(a.output/'ours_vs_power_per_mutant_seed42.csv',pairs)
    has_locked = any(r.get('mean_bounded_vrmse_mean') is not None for r in aggregates)
    lines=['# FNO采样多seed终评汇总','','所有数值读取各实验 `eval/global_metrics_denorm.json`；mean ± sample std（n=1 不伪造 std）。原始全字段见 CSV/JSON。','']
    for pool in ('mutation','lhs'):
        pool_aggs=[r for r in aggregates if r['pool']==pool and r['cohort']=='real_mutants']
        if not pool_aggs:
            continue
        sort_key = (lambda r: r['mean_bounded_vrmse_mean'] if r.get('mean_bounded_vrmse_mean') is not None else float('inf')) if has_locked else (lambda r: r['MAE_mean'])
        pool_aggs.sort(key=sort_key)
        if has_locked:
            lines += [f'## {pool}：real_mutants 多seed汇总（按 bVRMSE 排序）','',
                      '|方法|n|bVRMSE↓|Fit%↑|SafeRelL2↓|MAE↓|RMSE↓|6-Group↑|DivMAE↓|Corr↑|',
                      '|---|---|---|---|---|---|---|---|---|---|']
            for r in pool_aggs:
                lines.append('|'+'|'.join([
                    r['method'], str(r['n']),
                    _fmt_mean_std(r, 'mean_bounded_vrmse'),
                    _fmt_mean_std(r, 'fit_pass_rate', pct=True, digits=1),
                    _fmt_mean_std(r, 'safe_sample_channel_rel_l2'),
                    _fmt_mean_std(r, 'MAE'),
                    _fmt_mean_std(r, 'RMSE', digits=3),
                    _fmt_mean_std(r, 'six_group_accuracy', pct=True, digits=1),
                    _fmt_mean_std(r, 'division_count_mae', digits=3),
                    _fmt_mean_std(r, 'Correlation'),
                ])+'|')
        else:
            lines += [f'## {pool}：real_mutants 多seed汇总','','|方法|n|MAE↓|MSE↓|Relative L2↓|Corr↑|','|---|---|---|---|---|---|']
            for r in pool_aggs:
                lines.append('|'+'|'.join([r['method'],str(r['n'])]+[_fmt_mean_std(r,k,digits=5) for k in KEYS])+'|')
        lines+=['']
    if pairs:
        lines+=['## Ours同seed逐株比较（对Power，seed42）','','|池|方法|MAE胜/126|Relative胜/126|平均MAE差(ours-Power)|','|---|---|---|---|---|']
        for pool,method in sorted({(r['pool'],r['method']) for r in pairs}):
            group=[r for r in pairs if r['pool']==pool and r['method']==method]
            lines.append(f"|{pool}|{method}|{sum(r['MAE_delta']<0 for r in group)}/{len(group)}|{sum(r['rel_l2_delta']<0 for r in group)}/{len(group)}|{statistics.mean(r['MAE_delta'] for r in group):.5f}|")
    lines+=['','## 输出文件','',
            '- `all_final_metrics.csv`：全部实验、三种测试集合的全部原始字段。',
            '- `inventory.json`：原始 metrics、config、完成账本、文件 SHA256 及目录。',
            '- `mean_std.csv`：全部方法按池/测试集合的均值与标准差（含锁定核心指标 bVRMSE / Fit% / SafeRelL2 / MAE / RMSE / 6-Group / DivMAE 及历史 4 项）。',
            '- `per_mutant_metrics.csv`、`ours_vs_power_per_mutant_seed42.csv`：逐株原值和配对差。',
            '- `selection_diagnostics.csv`：选样耗时与机制诊断。','']
    (a.output/'report.md').write_text('\n'.join(lines))
    print(json.dumps(dict(experiments=len(records),all_metrics_rows=len(flat),per_mutant_rows=len(samples)),ensure_ascii=False))
    for r in aggregates:
        if r['cohort']=='real_mutants':
            if has_locked:
                print(r['pool'],r['method'],r['n'],f"bVRMSE={_fmt_mean_std(r,'mean_bounded_vrmse')}",f"MAE={_fmt_mean_std(r,'MAE')}")
            else:
                print(r['pool'],r['method'],r['n'],*[_fmt_mean_std(r,k) for k in KEYS])

if __name__=='__main__':main()
