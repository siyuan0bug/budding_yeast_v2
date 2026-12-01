"""HGGS GF: boundary training followed by repeated current-model global retention."""
from dataclasses import replace
import json
import numpy as np

from budding_yeast_v2.data.dataset_archive import atomic_json,fingerprint,file_sha256
from budding_yeast_v2.data.normalization import NormalizationStats
from budding_yeast_v2.utils.evaluation.checkpoints import load_sampling_checkpoint
from ..benchmark.runner import input_view
from ..benchmark.protocol import child_seed
from ..benchmark.rounds import fit_round
from ..query import LabelOracle
from ..baseline.hggs import gradient_degree
from ..baseline.geometry import gaussian_projection
from .hggs_stages import GFProvider,HGGSStages


GF_VERSION='hggs_gf_official_50_50_v4'


def hggs_gf_budget(final_budget,settings):
    final_budget=int(final_budget)
    if final_budget<5:raise ValueError('HGGS requires final budget >= 5 (at least 4 GF + 1 MGS)')
    return max(4,min(final_budget-1,int(round(final_budget*settings.gf_fraction))))


def _distribute_epochs(total,stages):
    total=max(int(total),int(stages))
    values=np.full(int(stages),total//int(stages),dtype=int)
    values[:total%int(stages)]+=1
    return values.tolist()


def hggs_gf_epochs(num_stages,final_epochs,settings):
    if settings.gf_stage_epochs is not None:
        return [int(settings.gf_stage_epochs)]*int(num_stages)
    target=(int(settings.gf_total_epochs) if settings.gf_total_epochs is not None
            else int(round(int(final_epochs)*settings.mgs_acquisition_fraction)))
    return _distribute_epochs(target,num_stages)


def hggs_mgs_schedule(gf_count,final_budget,final_epochs,settings):
    remaining=int(final_budget)-int(gf_count)
    if remaining<1:raise ValueError('HGGS MGS needs a positive remaining sample budget')
    cycles=min(int(settings.mgs_cycles),remaining)
    additions=np.full(cycles,remaining//cycles,dtype=int);additions[:remaining%cycles]+=1
    budgets=tuple(np.r_[int(gf_count),int(gf_count)+np.cumsum(additions)].astype(int).tolist())
    total=int(settings.mgs_total_epochs) if settings.mgs_total_epochs is not None else int(final_epochs)
    total=max(total,cycles+1)
    acq_total=max(cycles,min(total-1,int(round(total*settings.mgs_acquisition_fraction))))
    finish_epochs=total-acq_total
    epochs=tuple(_distribute_epochs(acq_total,cycles)+[int(finish_epochs)])
    return cycles,budgets,epochs


def boundary_scores(view, truth, reference, settings, seed, batch_size):
    physical=np.column_stack((view.params,view.initial))
    scale=physical.std(0);scale[scale<1e-8]=1.
    dimension=truth.shape[1]*truth.shape[2]
    projection=gaussian_projection(dimension,min(settings.output_sketch,dimension),seed)
    output=np.empty((len(view.ids),projection.shape[1]))
    for start in range(0,len(view.ids),batch_size):
        block=truth[start:start+batch_size]
        output[start:start+len(block)]=(reference.targets(block).flatten(1)@projection).numpy()
    return gradient_degree((physical-physical.mean(0))/scale,output,settings.neighbors,metric=settings.gradient_metric)


def prepare_hggs_initial(cohorts,root,cfg,directory,settings,*,device='cpu'):
    state=directory/'_state';state.mkdir(exist_ok=True);path=state/'hggs_gf.json'
    count=hggs_gf_budget(cfg.budgets[-1],settings)
    with np.load(root/f'{cohorts.pool}_inputs.npz',allow_pickle=False) as z:inputs={k:z[k] for k in z.files}
    with np.load(root/f'{cohorts.pool}_split.npz') as z:allowed=z['candidates']
    oracle=LabelOracle(cohorts.source,allowed,state/'hggs_label_access.json',track='B')
    if path.exists():
        result=json.loads(path.read_text())
        if result.get('gf_version')!=GF_VERSION:raise ValueError('HGGS GF policy changed; use a new experiment directory')
        selected=result['selected_ids']
    else:
        rng=np.random.default_rng(child_seed(cfg.seed,'hggs_gf'))
        n=min(len(allowed),count*settings.coarse_multiplier)
        if n<count:raise ValueError('HGGS coarse pool is smaller than GF retention quota')
        base_rows=np.asarray(cohorts.initial_rows,dtype=int)
        if len(base_rows)>=n:
            coarse=base_rows[:n].copy()
        else:
            extra=rng.choice(np.setdiff1d(allowed,base_rows),n-len(base_rows),replace=False)
            coarse=np.r_[base_rows,extra]
        truth=oracle.scoring_reader(coarse)['data']
        reference=NormalizationStats.fit(inputs['params'][cohorts.initial_rows],oracle.reveal(cohorts.initial_rows)['data'])
        degrees=boundary_scores(input_view(inputs,coarse), truth, reference, settings, cfg.seed, cfg.prediction_batch_size)
        boundary_count=min(count-1,max(2,int(round(count*settings.boundary_fraction))))
        boundary=coarse[np.argsort(-degrees,kind='stable')[:boundary_count]]
        steps=min(settings.global_steps,count-boundary_count)
        additions=np.full(steps,(count-boundary_count)//steps);additions[:(count-boundary_count)%steps]+=1
        budgets=np.r_[boundary_count,boundary_count+np.cumsum(additions)].astype(int).tolist()
        epochs=hggs_gf_epochs(len(budgets),cfg.epochs[-1],settings)
        provider=GFProvider(cohorts.source,inputs,coarse,truth,boundary,cfg.prediction_batch_size,device)
        phases=state/'hggs_pilot/phases';phases.mkdir(parents=True,exist_ok=True)
        stages=HGGSStages(provider,budgets,epochs,phases,reference,cohorts.initial_rows,
            cohorts.validation,'val_loss_synth',keep_phase_weights=False,
            resume_path=state/'hggs_pilot/primary/_state/resume.ckpt')
        snapshot=state/'hggs_pilot/dataset.json'
        provider.snapshot(snapshot,boundary_count,0)
        train_cfg=replace(cfg,budgets=(boundary_count,),epochs=(sum(epochs),),
            warmup=(min(int(cfg.warmup[0]),sum(epochs)-1),))
        model,_,_=fit_round(train_cfg,0,provider.training(boundary_count),cohorts.validation,
            state/'hggs_pilot/primary',child_seed(cfg.seed,'hggs_gf_model'),device=device,
            dataset_path=snapshot,identity=dict(role='hggs_continuous_gf',gf_version=GF_VERSION,
                normalization_reference=fingerprint(cohorts.initial_rows.tolist())),
            data_adapter=stages.adapt_data,after_epoch_callbacks=(stages,),reload_dataloaders_every_n_epochs=1)
        model.cpu()
        progress=json.loads((phases/'stages.json').read_text())
        if not progress['complete'] or len(progress['records'])!=len(budgets):raise RuntimeError('Incomplete HGGS GF stages')
        provider.restore(progress['provider']);selected=provider.rows
        last=state/'hggs_pilot/primary/_state/last_weights.ckpt'
        _,_,payload=load_sampling_checkpoint(last,device='cpu')
        boundary_set=set(map(int,boundary))
        result=dict(gf_version=GF_VERSION,selected_ids=selected,boundary_ids=boundary.tolist(),
            global_residual_ids=[i for i in selected if i not in boundary_set],
            gf_count=count,boundary_count=int(boundary_count),global_residual_count=int(count-boundary_count),
            gradient_metric=settings.gradient_metric,gf_budgets=budgets,gf_epochs=epochs,
            normalization_reference_ids=cohorts.initial_rows.tolist(),
            pilot_checkpoint=dict(policy='live_current_model_between_all_GF_stages',final_epoch=int(payload['epoch'])+1,
                final_sha256=file_sha256(last)),
            stages=progress['records'],shared_random_initial_overlap=len(set(selected)&set(map(int,cohorts.initial_rows))),
            coarse_source_ids=coarse.tolist(),coarse_labels=len(coarse),neighbors=settings.neighbors,
            global_steps=steps,task_adaptations=['trajectory sketch replaces oscillation frequency',
                'shared-source random coarse bank replaces paper LHS','shared-initial Z-score replaces fixed domain bounds',
                'FNO epoch budget replaces original full-batch MLP schedule'],
            source_trajectories_copied=False,initial_cohort_matches_shared_random=False)
        atomic_json(path,result)
    if len(selected)!=count or len(set(selected))!=count or not set(selected)<=set(map(int,allowed)):
        raise ValueError('Saved HGGS GF selection violates training-side budget')
    cohorts.initial_rows=np.asarray(selected,dtype=int);cohorts.initial_inputs=input_view(inputs,cohorts.initial_rows)
    return result
