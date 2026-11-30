"""Window-length ablations with refitted per-clip noise maxima."""
import numpy as np
from pathlib import Path
import hashlib


def bound_path(original,digest,locations):
    path=Path(locations.get(str(original),str(original)))
    actual=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(4*2**20),b''):actual.update(block)
    if actual.hexdigest()!=digest:raise ValueError('relocated input identity differs')
    return path


def rolling_trace(reduced,width):
    x=np.asarray(reduced,dtype='f8')
    if x.ndim!=3 or not len(x) or x.shape[2]!=3 or not np.isfinite(x).all() or (x<0).any() or not isinstance(width,int) or not 1<=width<=x.shape[1]:
        raise ValueError('nonnegative N x time x 3 errors and valid integer width required')
    c=np.concatenate([np.zeros((len(x),1,3)),np.cumsum(x,axis=1)],axis=1)
    return (c[:,width:]-c[:,:-width])/width


def fit_reference(maxima,concepts,stage):
    x=np.asarray(maxima,dtype='f8');ids=np.asarray(concepts)
    if x.ndim!=2 or x.shape[1]!=3 or ids.shape!=(len(x),) or not len(x) or not np.isfinite(x).all() or (x<0).any() or not np.isfinite(ids).all() or (ids!=np.floor(ids)).any() or (ids<0).any() or (ids>stage).any() or not (ids==stage).any() or (stage>0 and not (ids<stage).any()):
        raise ValueError('finite chronological noise maxima including current and history required')
    return dict(family='nccf_window_maxima_reference',version=1,recent_weight=.5,pseudo_count=1,
        current=np.sort(x[ids==stage],axis=0).tolist(),history=np.sort(x[ids<stage],axis=0).tolist())
