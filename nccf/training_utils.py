import random
from datetime import datetime, timezone
import time, json
from nccf.io import read, write, sha
from nccf.dataset import best_f1

def initialize(seed):
    import numpy as np
    import torch
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False


def make_runtime(cfg,epochs=None,device='cuda'):
    from nccf.model import ExpandedInterferenceRuntime
    return ExpandedInterferenceRuntime(device=device,epochs=epochs or cfg['model']['epochs'],
        batch_size=cfg['model']['batch_size'],lr=cfg['model']['lr'])


def scores(strategy,values,batch_size=16):
    """Actual adapted graph; PNN uses native task-free routing, never oracle IDs."""
    import numpy as np
    import torch
    from nccf.evaluation import reduce_errors
    result={'full_mse':[],'localized':[]}
    for a in range(0,len(values),batch_size):
        batch=values[a:a+batch_size]
        columns=getattr(strategy,'_columns',None)
        nets=columns if columns else [strategy._model]
        reduced=[];native_scores=[]
        for net in nets:
            net.model.eval();x=net._prepare_data(batch).to(net.device)
            adapter=None if columns else getattr(strategy,'_adapter',None)
            with torch.inference_mode():
                if adapter is None:y=net.forward_batch(x,apply_masking=False)[0]
                else:
                    adapter.eval();z,_=adapter(net.encode_batch(x),noise_std=0.)
                    y=net.reconstruct_from_latent(z)
                reduced.append(reduce_errors((x-y).square()[:,0].cpu().numpy()))
                native_scores.append(net.compute_anomaly_scores(x,y).cpu().numpy())
        if columns:
            # Float32 native scores/stats reproduce the registry's PNN routing.
            native=np.stack(native_scores).astype('f4')
            stats=np.asarray(strategy._column_score_stats,dtype='f4')
            standardized=(native-stats[:,0,None])/stats[:,1,None];chosen=standardized.argmin(0)
            full=standardized[chosen,np.arange(len(batch))]
            local=np.stack([r['localized'] for r in reduced])[chosen,np.arange(len(batch))]
        else:full=reduced[0]['full_mse'];local=reduced[0]['localized']
        result['full_mse'].extend(full.tolist());result['localized'].extend(local.tolist())
    return {k:np.asarray(v,dtype='f8') for k,v in result.items()}


def scaler(dataset,ids):
    import numpy as np
    total=np.zeros(64);squares=np.zeros(64);count=0
    for i in ids:
        x=np.asarray(dataset[i],dtype='f8');total+=x.sum(1);squares+=(x*x).sum(1);count+=x.shape[1]
    mean=total/count;std=np.sqrt(np.maximum(squares/count-mean*mean,1e-12))
    return mean[:,None],std[:,None]


def read_scaled(dataset,ids,mean,std):
    import numpy as np
    return np.stack([((np.asarray(dataset[i],dtype='f8')-mean)/std).astype('f4') for i in ids])


def threshold_stage(out,rows,ids,score_arrays,stage,first):
    import numpy as np
    available=[j for j,i in enumerate(ids) if rows[i]['role']=='val' and rows[i]['concept']<=stage]
    cal=[j for j,i in enumerate(ids) if rows[i]['role']=='cal' and rows[i]['concept']<=stage]
    records={}
    for key,s in score_arrays.items():
        optimum=best_f1([rows[ids[j]]['label'] for j in available],s[available])
        records[key]=dict(validation_f1=optimum['threshold'],
            first_stage_f1=first[key] if first else optimum['threshold'],
            noise_quantile=float(np.percentile(s[cal],97.5,method='higher')),
            validation_ids=[rows[ids[j]]['sample_id'] for j in available],validation_result=optimum)
    # Raw scores saved here contain only validation/calibration rows.
    np.savez_compressed(out/f'stage_{stage}_validation.npz',ids=np.asarray(ids),**score_arrays)
    write(out/f'stage_{stage}_threshold_lock.json',dict(status='locked',utc=datetime.now(timezone.utc).isoformat(),
        calibration_scores_sha256=sha(out/f'stage_{stage}_validation.npz'),thresholds=records))
    return records


def evaluate_stage(out,rows,ids,score_arrays,stage,cuts):
    import numpy as np
    from nccf.evaluation import detection_metrics
    records=[]
    for key,s in score_arrays.items():
        for policy in ['validation_f1','first_stage_f1','noise_quantile']:
            cutoff=cuts[key][policy]
            for domain in [-1]+sorted({r['concept'] for r in rows}):
                positions=[j for j,i in enumerate(ids) if domain==-1 or rows[i]['concept']==domain]
                if not positions:continue
                records.append(dict(stage=stage,domain=domain,score=key,policy=policy,
                    **detection_metrics([rows[ids[j]]['label'] for j in positions],s[positions],cutoff)))
    np.savez_compressed(out/f'stage_{stage}_test.npz',ids=np.asarray(ids),**score_arrays)
    write(out/f'stage_{stage}_metrics.json',records)
    return records


def portable(strategy,path):
    """Keep inference graphs, not cumulative raw replay/optimizer arrays."""
    import torch
    nets=getattr(strategy,'_columns',None) or [strategy._model]
    payload=dict(networks=[{k:v.detach().cpu() for k,v in n.model.state_dict().items()} for n in nets],
        column_score_stats=getattr(strategy,'_column_score_stats',None),
        adapter=getattr(strategy,'_adapter',None))
    torch.save(payload,path)
