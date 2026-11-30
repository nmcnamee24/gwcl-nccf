import os, json, time
from pathlib import Path
from datetime import datetime, timezone
from nccf.io import read, write, sha
from nccf.training_utils import initialize, make_runtime, scores, scaler, read_scaled, threshold_stage, evaluate_stage
from nccf.dataset import scenario_rows
from nccf.reproduce import require_compute as allocated, verify_run as verify_source
from nccf.reproduce import record_environment as environment
from nccf.training_utils import portable as save_graph
_STAGE = 0
def portable(strategy, path):
    global _STAGE
    save_graph(strategy,path)
    import shutil
    target=path.parent/f'stage_{_STAGE}.pt'
    if target.exists():raise FileExistsError(target)
    shutil.copy2(path,target);_STAGE += 1


def task_paths(root,index):
    cfg=read(root/'config.json');task=cfg['tasks'][index]
    out=root/'runs'/task['scenario']/f'{task["strategy"]}_seed{task["seed"]}'
    return cfg,task,out


def run_task(root,index):
    import h5py
    import numpy as np
    import torch
    from nccf.strategies.registry import create_strategy
    allocated(root);verify_source(root);cfg,task,out=task_paths(root,index)
    if read(root/'preflight_status.json')['status']!='passed':raise ValueError('preflight not passed')
    feature=read(root/'features_status.json')
    if feature['status']!='complete':raise ValueError('features not complete')
    if sha(root/'manifest.json')!=feature['manifest_sha256']:raise ValueError('feature cohort changed')
    if out.exists():raise FileExistsError('task output exists; preserve attempt')
    out.mkdir(parents=True);environment(out,'training');initialize(task['seed'])
    selected=scenario_rows(read(root/'manifest.json'),task['scenario']);rows=selected
    strategy=create_strategy(task['config'],make_runtime(cfg));stages=max(r['concept'] for r in rows)+1
    evidence=[i for i,r in enumerate(rows) if r['role'] in ('val','cal')]
    test=[i for i,r in enumerate(rows) if r['role']=='test'];first=None;all_records=[];cost=[];began=time.monotonic()
    scratch=Path(cfg['scratch_root'])/'models'/task['scenario']/f'{task["strategy"]}_seed{task["seed"]}'
    scratch.mkdir(parents=True,exist_ok=False)
    with h5py.File(feature['path']) as h:
        ds=h['logpower'];first_fit=[r['dataset_index'] for r in rows if r['role']=='fit' and r['concept']==0]
        mean,std=scaler(ds,first_fit);np.savez_compressed(out/'scaler.npz',mean=mean,std=std)
        v=read_scaled(ds,[rows[i]['dataset_index'] for i in evidence],mean,std)
        x=read_scaled(ds,[rows[i]['dataset_index'] for i in test],mean,std)
        for stage in range(stages):
            fit=[r for r in rows if r['role']=='fit' and r['concept']==stage]
            values=read_scaled(ds,[r['dataset_index'] for r in fit],mean,std)
            tick=time.monotonic();strategy.learn(values,concept_id=f'{task["scenario"]}_{stage}')
            torch.cuda.synchronize();elapsed=time.monotonic()-tick
            # Stage-zero frozen threshold remains fixed thereafter.
            validation=scores(strategy,v);cuts=threshold_stage(out,rows,evidence,validation,stage,first)
            if first is None:first={k:c['validation_f1'] for k,c in cuts.items()}
            locked=sha(out/f'stage_{stage}_threshold_lock.json')
            write(out/f'stage_{stage}_evaluation_started.json',dict(utc=datetime.now(timezone.utc).isoformat(),threshold_lock_sha256=locked))
            measured=scores(strategy,x);all_records.extend(evaluate_stage(out,rows,test,measured,stage,cuts))
            # Replace only this task's own inference snapshot after successful scoring.
            checkpoint=scratch/'latest.pt';portable(strategy,checkpoint)
            cost.append(dict(stage=stage,fit_ids=[r['sample_id'] for r in fit],fit_n=len(fit),
                learning_seconds=elapsed,elapsed_seconds=time.monotonic()-began,
                checkpoint_sha256=sha(checkpoint),checkpoint_bytes=checkpoint.stat().st_size,
                native_strategy_info=json.loads(json.dumps(strategy.additional_info(),default=str)),
                gpu_peak_bytes=torch.cuda.max_memory_allocated()))
            write(out/'cost.json',cost);write(out/'metrics.json',all_records)
            write(out/'status.json',dict(status='running',task=task,completed_stages=stage+1,stages=stages))
            print('TASK_STAGE',index,stage,stages,elapsed,flush=True)
            del values
        write(out/'status.json',dict(status='complete',task=task,stages=stages,
            checkpoint=str(checkpoint),checkpoint_sha256=sha(checkpoint),seconds=time.monotonic()-began,
            output_hashes={p.name:sha(p) for p in out.iterdir() if p.is_file() and p.name!='status.json'}))
