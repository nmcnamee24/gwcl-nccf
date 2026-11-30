"""Score-blind, source-disjoint metadata for the larger fitted-sum study."""
from collections import defaultdict
import random

RUNS = ('O3a', 'O3b', 'O4a', 'O4b')
SCENARIOS = {
    'within_O3a': ['O3a'], 'within_O3b': ['O3b'],
    'O3a_to_O3b': ['O3a', 'O3b'], 'O3_to_O4': list(RUNS),
    'within_O4a': ['O4a'], 'within_O4b': ['O4b'],
    'O4a_to_O4b': ['O4a', 'O4b'],
}


def partition_noise(pool, run, *, groups=200, per_group=50, seed=42):
    """Select distinct time strata, then whole-archive roles within each quarter.

    Pool entries have archive_start, source_files and quality-passing starts.
    Selecting metadata never inspects strain or model scores.
    """
    if groups % 40 or groups < 40 or per_group < 1:
        raise ValueError('groups must be a positive multiple of 40')
    pool = sorted((p for p in pool if len(p['starts']) >= per_group),
                  key=lambda p:p['archive_start'])
    if len(pool) < groups or len({p['archive_start'] for p in pool}) != len(pool):
        raise ValueError(f'{run}: insufficient unique eligible archive pairs')
    rng = random.Random(seed)
    chosen = [rng.choice(pool[len(pool)*i//groups:len(pool)*(i+1)//groups])
              for i in range(groups)]
    boundaries = [chosen[groups*i//4]['archive_start'] for i in (1, 2, 3)]
    rows = []
    for stage in range(4):
        n = groups//4
        roles = ['fit']*(n*6//10)+['cal']*(n//10)+['val']*(n//10)+['test']*(n*2//10)
        rng.shuffle(roles)
        for p, role in zip(chosen[stage*n:(stage+1)*n], roles, strict=True):
            starts = sorted(rng.sample(p['starts'], per_group))
            if any(b-a < 32 for a,b in zip(starts, starts[1:])):
                raise ValueError('overlapping noise parent contexts')
            for start in starts:
                rows.append(dict(run=run, stage=stage, role=role, label=0,
                    event=None, sample_id=f'{run}_H1L1_noise_{start}',
                    archive=f'{run}_background_{p["archive_start"]}',
                    source_archive_start=p['archive_start'], start_gps=start,
                    source_files=p['source_files']))
    return rows, boundaries


def split_events(events, boundaries, *, seed=42):
    """Keep transitive shared-file event components together across roles/stages."""
    events = sorted(events, key=lambda r:r['sample_id'])
    parent = list(range(len(events))); owners = {}
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    for i, r in enumerate(events):
        for names in r['source_files'].values():
            for name in names:
                if name in owners: parent[find(i)] = find(owners[name])
                else: owners[name] = i
    components = defaultdict(list)
    for i,r in enumerate(events): components[find(i)].append(r)
    strata = defaultdict(list)
    for group in components.values():
        stage = sum(min(r['event_gps'] for r in group) >= b for b in boundaries)
        strata[stage].append(group)
    rng = random.Random(seed); result = []
    for stage in range(4):
        groups = sorted(strata[stage], key=lambda g:tuple(r['sample_id'] for r in g))
        if len(groups) < 2:
            raise ValueError('each quarter needs separate validation/test event components')
        rng.shuffle(groups)
        nval = max(1, min(len(groups)-1, round(len(groups)/3)))
        for i,group in enumerate(groups):
            result.extend(dict(r, stage=stage, role='val' if i<nval else 'test') for r in group)
    return result


def audit_rows(rows):
    ids = set(); owners = {}; counts = defaultdict(int)
    for r in rows:
        if r['sample_id'] in ids: raise ValueError('duplicate sample ID')
        ids.add(r['sample_id'])
        if r['run'] not in RUNS or r['stage'] not in range(4): raise ValueError('invalid domain')
        if r['role'] not in ('fit','cal','val','test') or r['label'] not in (0,1):
            raise ValueError('invalid role or label')
        if r['label'] and r['role'] not in ('val','test'): raise ValueError('event in training/calibration')
        for names in r['source_files'].values():
            for name in names:
                owner = (r['run'],r['stage'],r['role'])
                if owners.setdefault(name,owner) != owner: raise ValueError('physical source crosses roles/domains')
        counts[f'{r["run"]}/{r["stage"]}/{r["role"]}/{r["label"]}'] += 1
    for run in {r['run'] for r in rows}:
        for stage in range(4):
            for role,label in [('fit',0),('cal',0),('val',0),('test',0),('val',1),('test',1)]:
                if not counts[f'{run}/{stage}/{role}/{label}']: raise ValueError('empty required domain role/class')
    return dict(status='passed',rows=len(rows),physical_sources=len(owners),counts=dict(counts))


def scenario_rows(rows, name):
    runs = SCENARIOS[name]
    return [dict(r, dataset_index=i, concept=runs.index(r['run'])*4+r['stage'])
            for i,r in enumerate(rows) if r['run'] in runs]


def best_f1(labels, scores):
    """Exact strict-threshold optimum in O(N log N), including signed PNN scores."""
    import numpy as np
    y=np.asarray(labels);s=np.asarray(scores,dtype='f8')
    if y.ndim!=1 or y.shape!=s.shape or set(y.tolist())!={0,1} or not np.isfinite(s).all():
        raise ValueError('finite scores and both validation classes required')
    order=np.argsort(s,kind='stable');s=s[order];y=y[order]
    tp=int(y.sum());total_noise=len(y)-tp;fp=total_noise;fn=0
    best=dict(threshold=float(np.nextafter(s[0],-np.inf)),tp=tp,fp=fp,fn=fn,tn=0)
    if not np.isfinite(best['threshold']):raise ValueError('finite threshold endpoint required')
    def ratio(r):return 2*r['tp'],2*r['tp']+r['fp']+r['fn']
    start=0
    while start<len(y):
        end=start+1
        while end<len(y) and s[end]==s[start]:end+=1
        positive=int(y[start:end].sum());tp-=positive;fn+=positive;fp-=end-start-positive
        candidate=dict(threshold=float(s[start]),tp=tp,fp=fp,fn=fn,tn=total_noise-fp)
        a,b=ratio(candidate);c,d=ratio(best)
        if a*d>=c*b:best=candidate
        start=end
    a,b=ratio(best)
    return dict(best,f1=a/b,n=len(y),events=int(y.sum()),noise=int((y==0).sum()),
                tie_rule='largest strict threshold among exact rational F1 ties')
