"""Small, label-free conditional score model and physical-source noise folds."""
import hashlib
from dataclasses import dataclass

import numpy as np

ARMS = ('energy', 'mean_scores', 'max_scores', 'conditional')


def _values(values):
    values = np.asarray(values, dtype='f8')
    if values.ndim != 2 or values.shape[1] != 3 or not len(values):
        raise ValueError('nonempty N x3 energy/replay/RPC scores required')
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError('finite nonnegative scores required')
    return values


def _scale(values):
    return np.maximum((np.percentile(values,75,axis=0)-np.percentile(values,25,axis=0))/1.349, 1e-8)


@dataclass(frozen=True)
class EnergyScoreFusion:
    centers: np.ndarray
    scales: np.ndarray
    coefficients: np.ndarray
    residual_centers: np.ndarray
    residual_scales: np.ndarray

    @property
    def energy_anchor(self):
        return [float(self.centers[0]), float(self.scales[0])]

    @classmethod
    def fit(cls, noise, energy_anchor=None):
        """Only noise arrays enter this API; no labels or cutoff optimization."""
        values = np.log1p(_values(noise))
        if len(values) < 4: raise ValueError('at least four noise score rows required')
        centers = np.median(values,axis=0); scales = _scale(values)
        if energy_anchor is not None:
            anchor=np.asarray(energy_anchor,dtype='f8')
            if anchor.shape!=(2,) or not np.isfinite(anchor).all() or anchor[1]<=0:
                raise ValueError('finite positive-scale energy anchor required')
            centers[0],scales[0]=anchor
        standardized=(values-centers)/scales
        design=np.column_stack([np.ones(len(values)), standardized[:,0]])
        x=standardized[:,0];y=standardized[:,1:]
        xc=x-x.mean();yc=y-y.mean(axis=0)
        slope=(xc@yc)/(xc@xc+.001*len(values))
        coefficients=np.stack([y.mean(axis=0)-x.mean()*slope,slope])
        residual=standardized[:,1:]-design@coefficients
        residual_centers=np.median(residual,axis=0)
        residual_scales=np.maximum(1.4826*np.median(abs(residual-residual_centers),axis=0),1e-8)
        return cls(centers,scales,coefficients,residual_centers,residual_scales)

    def score(self, values, correction_weight=.5):
        if not np.isfinite(correction_weight) or correction_weight<0:
            raise ValueError('finite nonnegative correction weight required')
        values=(np.log1p(_values(values))-self.centers)/self.scales
        design=np.column_stack([np.ones(len(values)),values[:,0]])
        residual=(values[:,1:]-design@self.coefficients-self.residual_centers)/self.residual_scales
        correction=np.clip(residual,0,3).mean(axis=1)/3
        result=dict(energy=values[:,0],mean_scores=values.mean(axis=1),
                    max_scores=values.max(axis=1),conditional=values[:,0]+correction_weight*correction)
        if not all(np.isfinite(v).all() for v in result.values()):
            raise ValueError('nonfinite fusion output')
        return result

    def state(self):
        return dict(version=1,centers=self.centers.tolist(),scales=self.scales.tolist(),
            coefficients=self.coefficients.tolist(),residual_centers=self.residual_centers.tolist(),
            residual_scales=self.residual_scales.tolist(),ridge=.001,correction_weight=.5,clip=3.)

    @classmethod
    def from_state(cls, state):
        if (state.get('version'),state.get('ridge'),state.get('correction_weight'),state.get('clip'))!=(1,.001,.5,3.):
            raise ValueError('unknown fusion recipe')
        names=['centers','scales','coefficients','residual_centers','residual_scales']
        arrays=[np.asarray(state[k],dtype='f8') for k in names]
        if any(a.shape!=shape or not np.isfinite(a).all() for a,shape in zip(arrays,[(3,),(3,),(2,2),(2,),(2,)])):
            raise ValueError('invalid fusion state shape or values')
        if np.any(arrays[1]<=0) or np.any(arrays[4]<=0):raise ValueError('positive scales required')
        return cls(*arrays)


def source_folds(rows):
    """Split entire connected physical sources within concept; never clip rows."""
    all_ids=[r['sample_id'] for r in rows]
    if len(set(all_ids))!=len(all_ids):raise ValueError('duplicate sample ID')
    owners={};cal=[]
    for r in rows:
        files={f for fs in r['source_files'].values() for f in fs}
        if not files:raise ValueError('physical source files required')
        owner=(r['concept'],r['role'])
        for f in files:
            if owners.setdefault(f,owner)!=owner:raise ValueError('physical source crosses concept or role')
        if r['role']=='cal':
            if r['label']!=0:raise ValueError('fusion fitting requires cal noise only')
            cal.append((r,files))
    parent=list(range(len(cal)));seen={}
    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]];i=parent[i]
        return i
    for i,(_,files) in enumerate(cal):
        for f in files:
            if f in seen:parent[find(i)]=find(seen[f])
            else:seen[f]=i
    components={}
    for i,(r,files) in enumerate(cal):components.setdefault(find(i),[]).append((r,files))
    concepts={}
    for group in components.values():
        files=sorted({f for _,fs in group for f in fs})
        key=hashlib.sha256('\n'.join(files).encode()).hexdigest()
        concepts.setdefault(group[0][0]['concept'],[]).append((key,group))
    result={}
    for concept,groups in concepts.items():
        if len(groups)<2:raise ValueError('two disjoint cal source groups per concept required')
        groups.sort(key=lambda x:x[0]);cut=len(groups)//2
        for i,(_,group) in enumerate(groups):
            for row,_ in group:result[row['sample_id']]='A' if i<cut else 'B'
    return result


def available_folds(rows,folds,stage):
    selected=[r for r in rows if r['role']=='cal' and r['concept']<=stage]
    if any(r['label']!=0 for r in selected):raise ValueError('cal noise only required')
    a=sorted(r['sample_id'] for r in selected if folds[r['sample_id']]=='A')
    b=sorted(r['sample_id'] for r in selected if folds[r['sample_id']]=='B')
    if not a or not b:raise ValueError('both noise folds must be populated')
    return a,b


def aligned_components(components,expected_ids):
    """The three component vectors must share exact unique ordered row IDs."""
    expected=np.asarray(expected_ids)
    if len(np.unique(expected))!=len(expected):raise ValueError('duplicate score IDs')
    if len(components)!=3:raise ValueError('energy, replay and RPC components required')
    for item in components:
        if not np.array_equal(item['ids'],expected):raise ValueError('component ID/order mismatch')
    return {key:_values(np.column_stack([item[key] for item in components]))
            for key in ['localized','full_mse']}
