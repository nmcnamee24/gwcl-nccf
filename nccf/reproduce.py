"""Portable entry points for the clean NCCF manuscript's frozen O4 cohorts.

Preparation, training and inference require a scheduled Linux compute allocation.
This launcher is new packaging code; its end-to-end numerical parity has not
been established by the packaging checks.
"""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

from nccf.io import read, write, sha, verify_checkpoint
PACKAGE = Path(__file__).resolve().parents[1]

def require_compute(root=None):
    if platform.system() != 'Linux' or not any(os.environ.get(k) for k in ('SLURM_JOB_ID','LSB_JOBID','PBS_JOBID')):
        raise RuntimeError('scheduled Linux compute allocation required')

def package_hashes():
    return {str(p.relative_to(PACKAGE)):sha(p) for folder in ['nccf','data'] for p in sorted((PACKAGE/folder).rglob('*')) if p.is_file() and '__pycache__' not in p.parts}

def verify_run(root):
    for name,digest in read(root/'input_hashes.json').items():
        if sha(root/name)!=digest:raise ValueError('run input changed: '+name)
    if package_hashes()!=read(root/'source_hashes.json'):
        raise ValueError('package source or frozen metadata changed since initialization')

def record_environment(root,name):
    import importlib.metadata
    packages={d.metadata['Name']:d.version for d in importlib.metadata.distributions()}
    write(root/(name+'_environment.json'),dict(utc=datetime.now(timezone.utc).isoformat(),python=sys.version,platform=platform.platform(),argv=sys.argv,packages=packages,scheduler={k:os.environ.get(k) for k in ['SLURM_JOB_ID','LSB_JOBID','PBS_JOBID']},threads={k:os.environ.get(k) for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','CUBLAS_WORKSPACE_CONFIG']}))

def validate_metadata():
    from nccf.dataset import audit_rows,scenario_rows
    from nccf.calibration import source_folds
    rows=read(PACKAGE/'data/manifest.json');archives=read(PACKAGE/'data/archives.json')
    audit=audit_rows(rows)
    if len(rows)!=20250 or {r['run'] for r in rows}!={'O4a','O4b'}:raise ValueError('paper cohort differs')
    names={n for r in rows for ns in r['source_files'].values() for n in ns}
    if names!=set(archives):raise ValueError('archive inventory differs from manifest')
    for name,row in archives.items():
        if name!=Path(name).name or row['filename']!=name or len(row['md5'])!=32 or not row['url'].startswith('https://gwosc.org/archive/data/') or not row['url'].endswith('/'+name):raise ValueError('invalid official archive descriptor')
    for scenario in read(PACKAGE/'data/config.json')['scenarios']:source_folds(scenario_rows(rows,scenario))
    return audit

def init(root):
    validate_metadata();root.mkdir(parents=True,exist_ok=False)
    for name in ['manifest.json','archives.json']:shutil.copy2(PACKAGE/'data'/name,root/name)
    cfg=read(PACKAGE/'data/config.json');cfg.update(scratch_root=str(root/'scratch'),raw_cache_roots=[],feature_workers=1,scratch_reserve_bytes=16*2**30)
    write(root/'config.json',cfg);write(root/'source_hashes.json',package_hashes())
    write(root/'input_hashes.json',{name:sha(root/name) for name in ['manifest.json','archives.json','config.json']})
    write(root/'status.json',dict(status='initialized',scope='new reproduction attempt, not published results',source='data/config.json'))
    record_environment(root,'initialization')

def prepare(root):
    require_compute(root);verify_run(root)
    import h5py
    import numpy as np
    from nccf.preprocess import download
    from nccf.preprocess import process_row
    rows=read(root/'manifest.json');archives=read(root/'archives.json');cfg=read(root/'config.json')
    target=Path(cfg['scratch_root'])/'fitted_sum.h5';target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists() or target.with_suffix('.part').exists():raise FileExistsError('preserve previous feature attempt')
    if shutil.disk_usage(target.parent).free<len(rows)*64*4096*4+cfg['scratch_reserve_bytes']:raise OSError('insufficient scratch and reserve')
    raw=root/'scratch/acquisition/raw';raw.mkdir(parents=True,exist_ok=True)
    groups=defaultdict(list)
    for i,row in enumerate(rows):groups[tuple(sorted(n for ns in row['source_files'].values() for n in ns))].append(i)
    record_environment(root,'preprocessing');receipts={};features=[]
    with h5py.File(target.with_suffix('.part'),'x') as h:
        ds=h.create_dataset('logpower',(len(rows),64,4096),dtype='f4',chunks=(1,64,4096),compression='lzf')
        for names,indices in groups.items():
            for name in names:receipts[name]=download(archives[name],raw/name,128*2**20)
            for i in indices:
                result=process_row(rows[i],{name:raw/name for name in names},cfg,direct_check=(i==0));z=result['logpower'][1,2]
                if z.shape!=(64,4096) or not np.isfinite(z).all():raise ValueError('invalid feature')
                ds[i]=z;features.append(dict(index=i,sample_id=rows[i]['sample_id'],sha256=hashlib.sha256(z.tobytes()).hexdigest(),fit=result['fit']))
            h.flush()
            write(root/'acquisition_receipts.json',receipts);write(root/'features_progress.json',dict(processed=len(features),total=len(rows)))
            for name in names:(raw/name).unlink()
            print('prepared',len(features),'/',len(rows),flush=True)
    target.with_suffix('.part').rename(target)
    with h5py.File(target) as h:
        for row in features:
            if hashlib.sha256(h['logpower'][row['index']].tobytes()).hexdigest()!=row['sha256']:raise ValueError('feature readback differs')
    write(root/'feature_rows.json',sorted(features,key=lambda r:r['index']))
    write(root/'features_status.json',dict(status='complete',path=str(target),sha256=sha(target),rows=len(rows),manifest_sha256=sha(root/'manifest.json')))

def train(root,index):
    require_compute(root);verify_run(root)
    import torch
    if not torch.cuda.is_available():raise RuntimeError('allocated CUDA GPU required')
    cfg=read(root/'config.json')
    if index is None or not 0<=index<len(cfg['tasks']):raise ValueError('valid --index required; see data/config.json tasks')
    feature=read(root/'features_status.json')
    if sha(feature['path'])!=feature['sha256']:raise ValueError('feature checksum differs')
    # Match the parent registry import before seed initialization; load runtime
    # after initialization inside the inherited training loop.
    from nccf.strategies import registry
    from nccf.strategies.moe_batched_inference import BatchedInferenceMoE
    native=registry.create_strategy
    def factory(settings,model):
        if settings['name']=='moe_adapters':return BatchedInferenceMoE(model,**registry.normalize_strategy_config(settings)['params'])
        return native(settings,model)
    registry.create_strategy=factory
    write(root/'preflight_status.json',dict(status='passed',scope='portable input binding and CUDA availability; historical full-suite/model-parity admission is not repeated here'))
    from nccf.training import run_task
    run_task(root,index)

def fuse(root,scenario,seed):
    require_compute(root);verify_run(root)
    import numpy as np
    import torch
    import h5py
    from nccf.dataset import scenario_rows,best_f1
    from nccf.calibration import source_folds,available_folds
    from nccf.scoring import window_trace,evidence
    from nccf.evaluation import detection_metrics
    from nccf.model import VectorBandWindow
    from nccf.training_utils import read_scaled
    cfg=read(root/'config.json')
    if scenario not in cfg['scenarios'] or seed not in cfg['seeds']:raise ValueError('paper scenario/seed required')
    rows=scenario_rows(read(root/'manifest.json'),scenario);folds=source_folds(rows)
    paths=[root/'runs'/scenario/f'{name}_seed{seed}' for name in ['replay_only','rpc']]
    if any(read(p/'status.json')['status']!='complete' for p in paths):raise ValueError('both component tasks must complete')
    for path in paths:
        for filename,digest in read(path/'status.json')['output_hashes'].items():
            if sha(path/filename)!=digest:raise ValueError('component output differs: '+filename)
    feature=read(root/'features_status.json')
    if sha(feature['path'])!=feature['sha256']:raise ValueError('feature file differs')
    out=root/'fusion'/scenario/f'seed{seed}';out.mkdir(parents=True,exist_ok=False)
    record_environment(out,'inference')
    with np.load(paths[0]/'scaler.npz',allow_pickle=False) as z:mean,std=z['mean'],z['std']
    with np.load(paths[1]/'scaler.npz',allow_pickle=False) as z:
        np.testing.assert_array_equal(mean,z['mean']);np.testing.assert_array_equal(std,z['std'])
    allmetrics=[]
    with h5py.File(feature['path']) as h:
        def traces(ids,nets):
            values=read_scaled(h['logpower'],[rows[i]['dataset_index'] for i in ids],mean,std)
            x=torch.from_numpy(values[:,None]).cuda();columns=[window_trace(values*values)]
            with torch.inference_mode():
                for net in nets:columns.append(window_trace((x-net(x)[0]).square()[:,0].cpu().numpy()))
            return np.stack(columns,axis=2)
        for stage in range(max(r['concept'] for r in rows)+1):
            nets=[];checkpoint_hashes=[]
            for name in ['replay_only','rpc']:
                checkpoint=root/'scratch/models'/scenario/f'{name}_seed{seed}'/f'stage_{stage}.pt'
                training_dir=root/'runs'/scenario/f'{name}_seed{seed}'
                verify_checkpoint(training_dir,stage,checkpoint)
                payload=torch.load(checkpoint,map_location='cpu',weights_only=False)
                if len(payload['networks'])!=1 or payload['adapter'] is not None:raise ValueError('plain component graph required')
                net=VectorBandWindow().cuda().eval();net.load_state_dict(payload['networks'][0],strict=True);nets.append(net);checkpoint_hashes.append(sha(checkpoint))
            a,b=available_folds(rows,folds,stage);a=set(a);b=set(b)
            aid=[i for i,r in enumerate(rows) if r['sample_id'] in a]
            maxima=[]
            for start in range(0,len(aid),cfg['model']['batch_size']):maxima.extend(traces(aid[start:start+cfg['model']['batch_size']],nets).max(1))
            maxima=np.asarray(maxima);concepts=np.asarray([rows[i]['concept'] for i in aid])
            state=dict(current=np.sort(maxima[concepts==stage],axis=0).tolist(),history=np.sort(maxima[concepts<stage],axis=0).tolist())
            def score(ids):
                result=[]
                for start in range(0,len(ids),cfg['model']['batch_size']):
                    local=traces(ids[start:start+cfg['model']['batch_size']],nets)
                    result.extend(evidence(state,local).mean(2).max(1).tolist())
                return np.asarray(result)
            validation=[i for i,r in enumerate(rows) if (r['role']=='val' and r['concept']<=stage) or r['sample_id'] in b]
            vs=score(validation);vp=[j for j,i in enumerate(validation) if rows[i]['role']=='val'];bp=[j for j,i in enumerate(validation) if rows[i]['sample_id'] in b]
            optimum=best_f1([rows[validation[j]]['label'] for j in vp],vs[vp])
            cutoffs=dict(validation_f1=optimum['threshold'],noise_quantile=float(np.percentile(vs[bp],97.5,method='higher')))
            write(out/f'stage_{stage}_lock.json',dict(stage=stage,state=state,checkpoint_sha256=checkpoint_hashes,reference_ids=sorted(a),threshold_noise_ids=sorted(b),validation_ids=[rows[validation[j]]['sample_id'] for j in vp],cutoffs=cutoffs))
            test=[i for i,r in enumerate(rows) if r['role']=='test'];ts=score(test)
            np.savez_compressed(out/f'stage_{stage}_scores.npz',ids=test,scores=ts)
            for policy,cutoff in cutoffs.items():
                for concept in [-1]+list(range(max(r['concept'] for r in rows)+1)):
                    take=[j for j,i in enumerate(test) if concept==-1 or rows[i]['concept']==concept]
                    allmetrics.append(dict(stage=stage,concept=concept,policy=policy,**detection_metrics([rows[test[j]]['label'] for j in take],ts[take],cutoff)))
            del nets;torch.cuda.empty_cache();write(out/'metrics.json',allmetrics)
    write(out/'status.json',dict(status='complete',scope='new reproduction; compare with results/ before claiming paper parity'))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=['check','init','prepare','train','fuse']);p.add_argument('--root',type=Path);p.add_argument('--index',type=int);p.add_argument('--scenario',choices=['within_O4a','within_O4b','O4a_to_O4b']);p.add_argument('--seed',type=int,choices=[1,2,3]);a=p.parse_args()
    if a.phase=='check':print(json.dumps(validate_metadata(),indent=2));return
    if a.root is None:p.error('--root is required')
    root=a.root.resolve()
    if a.phase=='init':init(root)
    elif a.phase=='prepare':prepare(root)
    elif a.phase=='train':train(root,a.index)
    else:fuse(root,a.scenario,a.seed)
if __name__=='__main__':main()
