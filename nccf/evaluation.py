"""Explicit protocol and metric definitions for the frozen O4b interference cohort."""
from collections import Counter
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

REPRESENTATIONS = {'h1':(0,0), 'original_l1':(0,1), 'original_sum':(0,2),
    'original_difference':(0,3), 'fitted_l1':(1,1), 'fitted_sum':(1,2), 'fitted_difference':(1,3)}


def assign_domains(rows):
    starts=sorted({r['source_archive_start'] for r in rows if not r['label']})
    if len(starts)!=64:raise ValueError('64 inherited background source archives required')
    bounds=[starts[i] for i in [16,32,48]]
    return [dict(r,run='O4b',stage=sum((r['event_gps'] if r['label'] else r['source_archive_start'])>=b for b in bounds)) for r in rows]


def audit_domains(rows):
    ids=set();sources={};archives={};summary=[];seen_cal=0
    for r in rows:
        if r['sample_id'] in ids:raise ValueError('duplicate sample ID')
        ids.add(r['sample_id'])
        if r['role'] not in ['fit','val','cal','test','event'] or (r['role']=='event')!=bool(r['label']):
            raise ValueError('event-only labels/known roles required')
        if r['run']!='O4b' or r['stage'] not in range(4):raise ValueError('wrong run/domain')
        if archives.setdefault(r['archive'],(r['role'],r['stage']))!=(r['role'],r['stage']):
            raise ValueError('source archive crosses role or domain')
        for names in r['source_files'].values():
            for name in names:
                if sources.setdefault(name,r['role'])!=r['role']:raise ValueError('physical file crosses roles')
    for stage in range(4):
        counts=Counter(r['role'] for r in rows if r['stage']==stage);seen_cal+=counts['cal']
        if not all(counts[k] for k in ['fit','test','event']) or not seen_cal:
            raise ValueError('domain requires fit/test/event and available seen calibration')
        summary.append(dict(stage=stage,counts=dict(counts),seen_calibration=seen_cal))
    return summary


def fit_scaler(values,rows):
    ids=[i for i,r in enumerate(rows) if r['role']=='fit' and not r['label'] and r['stage']==0]
    if not ids:raise ValueError('stage-zero fit noise required')
    x=np.asarray(values[ids],dtype='f8')
    return x.mean((0,2))[:,None],np.maximum(x.std((0,2)),1e-6)[:,None]


def threshold(values):
    x=np.asarray(values)
    if x.ndim!=1 or not len(x) or not np.isfinite(x).all():raise ValueError('finite calibration required')
    return float(np.percentile(x,97.5,method='higher'))


def detection_metrics(labels,scores,cutoff):
    y=np.asarray(labels);s=np.asarray(scores,dtype='f8')
    if y.ndim!=1 or y.shape!=s.shape or not len(y) or not np.isin(y,[0,1]).all() or not np.isfinite(s).all() or not np.isfinite(cutoff):
        raise ValueError('finite binary-labeled scores and cutoff required')
    p=s>cutoff;tp=int(np.sum(p&(y==1)));fp=int(np.sum(p&(y==0)))
    fn=int(np.sum(~p&(y==1)));tn=int(np.sum(~p&(y==0)))
    div=lambda a,b:a/b if b else 0.
    precision=div(tp,tp+fp);recall=div(tp,tp+fn);specificity=div(tn,tn+fp)
    fbeta=lambda b:div((1+b*b)*tp,(1+b*b)*tp+b*b*fn+fp)
    denominator=float((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))**.5
    return dict(n=len(y),noise=tn+fp,mergers=tp+fn,tp=tp,fp=fp,fn=fn,tn=tn,
        precision=precision,recall=recall,specificity=specificity,npv=div(tn,tn+fn),
        fpr=div(fp,fp+tn),fnr=div(fn,fn+tp),accuracy=div(tp+tn,len(y)),
        balanced_accuracy=(recall+specificity)/2 if len(set(y))==2 else None,
        f1=fbeta(1),f05=fbeta(.5),f2=fbeta(2),mcc=div(tp*tn-fp*fn,denominator),
        auroc=float(roc_auc_score(y,s)) if len(set(y))==2 else None,
        average_precision=float(average_precision_score(y,s)) if len(set(y))==2 else None,
        threshold=float(cutoff))


def reduce_errors(errors):
    x=np.asarray(errors)
    if x.ndim!=3 or x.shape[1:]!=(64,4096) or not np.isfinite(x).all() or np.any(x<0):
        raise ValueError('finite nonnegative N x64x4096 errors required')
    trace=x[:,:,1024:-1024].mean(1,dtype='f8')
    c=np.concatenate([np.zeros((len(x),1)),np.cumsum(trace,axis=1)],axis=1)
    return dict(full_mse=x.mean((1,2),dtype='f8'),localized=((c[:,205:]-c[:,:-205])/205).max(1))


