import numpy as np
import pytest
from nccf.dataset import partition_noise, split_events, audit_rows, scenario_rows, best_f1


def pool(n=44):
    return [dict(archive_start=i*4096, starts=[i*4096+32+j*64 for j in range(4)],
                 source_files={'H1':[f'h{i}'],'L1':[f'l{i}']}) for i in range(n)]


def events():
    return [dict(run='O3a',label=1,event=f'e{i}',event_gps=100+i*4096,
                 start_gps=84+i*4096,sample_id=f'e{i}',archive=f'e{i}',
                 source_files={'H1':[f'eh{i}'],'L1':[f'el{i}']}) for i in range(24)]


def test_noise_roles_are_whole_archives_and_reproducible():
    a,b=partition_noise(pool(),'O3a',groups=40,per_group=3)
    assert (a,b)==partition_noise(pool(),'O3a',groups=40,per_group=3)
    assert len(a)==120
    assert {r['role'] for r in a}=={'fit','cal','val','test'}
    for name in {r['archive'] for r in a}:
        assert len({(r['role'],r['stage']) for r in a if r['archive']==name})==1


def test_too_few_sources_rejected():
    with pytest.raises(ValueError):partition_noise(pool(39),'O3a',groups=40,per_group=3)


def test_event_transitive_overlap_stays_together():
    e=events();e[1]['source_files']['H1']=e[0]['source_files']['H1']
    e[2]['source_files']['L1']=e[1]['source_files']['L1']
    result=split_events(e,[6*4096,12*4096,18*4096])
    assert len({(r['role'],r['stage']) for r in result if r['event'] in ['e0','e1','e2']})==1
    assert all(r['role'] in ('val','test') for r in result)


def test_scenario_order_and_physical_overlap_audit():
    noise,bounds=partition_noise(pool(200),'O3a',groups=200,per_group=3)
    e=events()
    for i,r in enumerate(e):r['event_gps']=i*8*4096+100
    rows=noise+split_events(e,bounds)
    assert audit_rows(rows)['status']=='passed'
    scoped=scenario_rows(rows,'O3a_to_O3b')
    assert max(r['concept'] for r in scoped)==3
    bad=[dict(r) for r in rows];bad[-1]['source_files']=bad[0]['source_files']
    with pytest.raises(ValueError):audit_rows(bad)


@pytest.mark.parametrize('scores',[[0,0,1,1,2,3],[-3,-2,-1,0,1,2],[1]*6])
def test_optimum_matches_independent_exhaustion(scores):
    labels=np.array([0,1,0,1,1,0]);s=np.array(scores,dtype=float)
    candidates=np.r_[np.nextafter(s.min(),-np.inf),np.unique(s)]
    def f(t):
        p=s>t;tp=int(sum(p&(labels==1)));fp=int(sum(p&(labels==0)));fn=int(sum(~p&(labels==1)))
        return 2*tp/(2*tp+fp+fn)
    wanted=max(candidates,key=lambda t:(f(t),t));got=best_f1(labels,s)
    assert got['threshold']==wanted
    assert got['f1']==f(wanted)


def test_signed_and_nonfinite_score_validation():
    assert best_f1([0,1],[-2,-1])['f1']==1
    with pytest.raises(ValueError):best_f1([0,0],[1,2])
    with pytest.raises(ValueError):best_f1([0,1],[1,np.nan])
