"""Experimental aligned temporal evidence and noise-only local conditioning.

This module does not replace NCCF. Empirical window references are dependent;
calibration cutoffs must be fitted separately on whole disjoint noise sources.
"""
from dataclasses import dataclass
from copy import deepcopy
import numpy as np


def _traces(x):
    x=np.asarray(x,dtype='f8')
    if x.ndim!=3 or x.shape[2]!=3 or not x.shape[0] or not x.shape[1] or not np.isfinite(x).all() or (x<0).any():
        raise ValueError('finite nonnegative N x windows x3 traces required')
    return x


def window_trace(errors,*,start=1024,stop=3072,width=205):
    x=np.asarray(errors)
    if x.ndim!=3 or not len(x) or not np.isfinite(x).all() or (x<0).any() or not 0<=start<stop<=x.shape[2] or not 1<=width<=stop-start:
        raise ValueError('nonnegative error maps and valid support required')
    trace=x[:,:,start:stop].mean(1,dtype='f8')
    c=np.concatenate([np.zeros((len(x),1)),np.cumsum(trace,axis=1)],axis=1)
    return (c[:,width:]-c[:,:-width])/width


def evidence(state,x):
    x=np.asarray(x,dtype='f8')
    if x.shape[-1:]!=(3,) or not x.size or not np.isfinite(x).all() or (x<0).any():raise ValueError('three nonnegative component scores required')
    refs=[np.asarray(state[k],dtype='f8').reshape(-1,3) for k in ['current','history']]
    if not len(refs[0]) or any(not np.isfinite(a).all() or (a<0).any() or (np.diff(a,axis=0)<0).any() for a in refs):
        raise ValueError('sorted finite current and historical references required')
    shape=x.shape;z=x.reshape(-1,3)
    counts=[np.column_stack([len(a)-np.searchsorted(a[:,k],z[:,k],side='left') for k in range(3)]) for a in refs]
    n=sum(map(len,refs))
    if len(refs[1]):mass=.5*(counts[0]/len(refs[0])+counts[1]/len(refs[1]));p=(n*mass+1)/(n+1)
    else:p=(counts[0]+1)/(n+1)
    return (-np.log(p)).reshape(shape)


def pool_scores(traces,state,conditional=None):
    x=_traces(traces);q=evidence(state,x);w=x.shape[1]
    shifted=np.stack([q[:,:,0],np.roll(q[:,:,1],w//3,axis=1),np.roll(q[:,:,2],2*w//3,axis=1)],axis=2)
    result=dict(energy=x[:,:,0].max(1),original=evidence(state,x.max(1)).mean(1),
                aligned=q.mean(2).max(1),shifted=shifted.mean(2).max(1))
    if conditional is not None:result['conditional']=(q.mean(2)+.25*conditional.score(x).mean(2)).max(1)
    return result


@dataclass(frozen=True)
class ConditionalLocal:
    saved:dict

    @classmethod
    def fit(cls,noise,concepts,stage,*,bins=6,stride=64,minimum=16):
        x=_traces(noise);ids=np.asarray(concepts)
        if not isinstance(stage,(int,np.integer)) or stage<0 or ids.shape!=(len(x),) or not np.isfinite(ids).all() or (ids!=np.floor(ids)).any() or (ids<0).any() or (ids>stage).any():raise ValueError('chronological noise concepts required')
        if len(x)<4 or not (ids==stage).any() or (stage and not (ids<stage).any()):raise ValueError('current and historical noise clips required')
        if not isinstance(bins,int) or bins<1 or not isinstance(stride,int) or stride<1 or not isinstance(minimum,int) or minimum<1:raise ValueError('positive bin, stride and fallback parameters required')
        positions=np.unique(np.r_[np.arange(0,x.shape[1],stride),x.shape[1]-1]);sample=x[:,positions,:]
        edges=np.unique(np.quantile(sample[:,:,0],np.arange(1,bins)/bins)).tolist()
        groups=[]
        for mask in [ids==stage,ids<stage]:
            a=sample[mask].reshape(-1,3);bucket=np.searchsorted(edges,a[:,0],side='right')
            references=[]
            for b in range(len(edges)+1):
                local=a[bucket==b,1:]
                if len(local)<minimum:local=a[:,1:]
                references.append(np.sort(local,axis=0).tolist())
            groups.append(dict(clips=int(mask.sum()),all_windows=len(a),references=references))
        return cls(dict(family='nccf_local_conditional',version=1,stage=int(stage),edges=edges,groups=groups,
                        stride=stride,minimum=minimum,requested_bins=bins,reference_positions=positions.tolist(),recent_weight=.5,pseudo_count=1,correction_weight=.25))

    def score(self,traces):
        x=_traces(traces);bucket=np.searchsorted(self.saved['edges'],x[:,:,0],side='right');flat=x.reshape(-1,3);buckets=bucket.ravel();masses=[]
        for group in self.saved['groups']:
            mass=np.zeros((len(flat),2))
            if group['clips']:
                for b,ref in enumerate(group['references']):
                    take=buckets==b;a=np.asarray(ref).reshape(-1,2)
                    for k in range(2):mass[take,k]=(len(a)-np.searchsorted(a[:,k],flat[take,k+1],side='left'))/len(a)
            masses.append(mass)
        total=sum(g['clips'] for g in self.saved['groups'])
        mass=.5*(masses[0]+masses[1]) if self.saved['groups'][1]['clips'] else masses[0]
        return (-np.log((total*mass+1)/(total+1))).reshape(x.shape[0],x.shape[1],2)

    def state(self):return deepcopy(self.saved)

    @classmethod
    def from_state(cls,state):
        s=deepcopy(state)
        if (s.get('family'),s.get('version'),s.get('recent_weight'),s.get('pseudo_count'),s.get('correction_weight'))!=('nccf_local_conditional',1,.5,1,.25):raise ValueError('unknown local conditional recipe')
        edges=np.asarray(s['edges']);groups=s['groups'];stage=s['stage']
        if edges.ndim!=1 or not np.isfinite(edges).all() or (np.diff(edges)<=0).any() or len(groups)!=2 or not isinstance(stage,int) or stage<0:raise ValueError('invalid conditional state')
        for group in groups:
            if not isinstance(group['clips'],int) or group['clips']<0 or len(group['references'])!=len(edges)+1:raise ValueError('invalid reference group')
            for ref in group['references']:
                a=np.asarray(ref).reshape(-1,2)
                if (group['clips']>0 and not len(a)) or not np.isfinite(a).all() or (a<0).any() or (np.diff(a,axis=0)<0).any():raise ValueError('invalid conditional references')
        if not groups[0]['clips'] or (stage==0 and groups[1]['clips']) or (stage>0 and not groups[1]['clips']):raise ValueError('invalid current/history groups')
        return cls(s)


def control_column(scores):
    """Accept historical sealed and current display keys without changing values."""
    for key in ['nccf','rank_average']:
        if key in scores:return np.asarray(scores[key],dtype='f8')
    raise ValueError('NCCF control evidence absent')
