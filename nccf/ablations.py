"""Fixed, noise-only final-checkpoint NCCF ablations; no model training."""
import itertools
import numpy as np

COMPONENTS = ('energy', 'replay', 'rpc')
WEIGHTS = (0., .25, .5, .75, 1.)


def references(state):
    refs = [np.asarray(state[k], dtype='f8').reshape(-1, 3) for k in ('current', 'history')]
    if not len(refs[0]) or any(not np.isfinite(a).all() or (a < 0).any() or (np.diff(a, axis=0) < 0).any() for a in refs):
        raise ValueError('sorted finite nonnegative current/history references required')
    return refs


def tail_evidence(state, x, weight=.5):
    a, b = references(state)
    x = np.asarray(x, dtype='f8')
    if not 0 <= weight <= 1 or x.shape[-1:] != (3,) or not x.size or not np.isfinite(x).all() or (x < 0).any():
        raise ValueError('valid weight and three nonnegative component scores required')
    z = x.reshape(-1, 3)
    ca = np.column_stack([len(a)-np.searchsorted(a[:, k], z[:, k], side='left') for k in range(3)])
    if len(b):
        cb = np.column_stack([len(b)-np.searchsorted(b[:, k], z[:, k], side='left') for k in range(3)])
        mass = weight*ca/len(a)+(1-weight)*cb/len(b)
    else:
        mass = ca/len(a)
    n = len(a)+len(b)
    return (-np.log((n*mass+1)/(n+1))).reshape(x.shape)


def zscore_parameters(state):
    a, b = references(state)
    mean = .5*(a.mean(0)+b.mean(0)) if len(b) else a.mean(0)
    second = .5*((a*a).mean(0)+(b*b).mean(0)) if len(b) else (a*a).mean(0)
    return mean, np.maximum(np.sqrt(np.maximum(0., second-mean*mean)), 1e-12)


def score_batch(x, state):
    x = np.asarray(x, dtype='f8')
    if x.ndim != 3 or not len(x) or not x.shape[1]:
        raise ValueError('N x windows x 3 traces required')
    q = tail_evidence(state, x)
    scores = {}
    for size in range(1, 4):
        for subset in itertools.combinations(range(3), size):
            name = 'all' if size == 3 else '_'.join(COMPONENTS[k] for k in subset)
            scores['components_'+name] = q[:, :, subset].mean(2).max(1)
    for k, name in enumerate(COMPONENTS):
        scores['raw_'+name] = x[:, :, k].max(1)
    scores['raw_replay_rpc_aligned'] = x[:, :, 1:].mean(2).max(1)
    scores['raw_replay_rpc_maxima'] = x[:, :, 1:].max(1).mean(1)
    scores['raw_all_aligned'] = x.mean(2).max(1)
    for weight in WEIGHTS:
        scores[f'calibration_current_{round(weight*100):03d}'] = (
            q if weight == .5 else tail_evidence(state, x, weight)
        ).mean(2).max(1)
    mean, std = zscore_parameters(state)
    scores['calibration_zscore'] = ((x-mean)/std).mean(2).max(1)
    return scores


def fpr_cutoff(noise, alpha):
    noise = np.asarray(noise, dtype='f8')
    if noise.ndim != 1 or not len(noise) or not np.isfinite(noise).all() or not 0 < alpha < 1:
        raise ValueError('finite noise vector and FPR in (0,1) required')
    return float(np.sort(noise)[len(noise)-int(np.floor(alpha*len(noise)))-1])
