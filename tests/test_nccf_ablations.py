"""Small synthetic mathematical contracts for the frozen ablation recipes."""
import importlib
import numpy as np
import pytest


def api():
    try:
        return importlib.import_module('nccf.ablations')
    except ModuleNotFoundError:
        try:
            return importlib.import_module('nccf_ablations')
        except ModuleNotFoundError:
            pytest.fail('NCCF ablation implementation is missing')


def test_weighted_tail_ties_and_fixed_pseudocount():
    m=api();s={'current':[[2,2,2],[4,4,4]],'history':[[1,1,1]]};x=np.array([[[2.,4.,5.]]])
    np.testing.assert_allclose(m.tail_evidence(s,x,.5),[[[-np.log(.625),-np.log(.4375),-np.log(.25)]]])
    np.testing.assert_allclose(m.tail_evidence(s,x,1),[[[0,-np.log(.625),-np.log(.25)]]])
    np.testing.assert_allclose(m.tail_evidence(s,x,0),np.full((1,1,3),np.log(4)))


def test_alignment_and_raw_cost_controls():
    m=api();s={'current':[[0,0,0],[1,1,1]],'history':[]};x=np.eye(3)[None]*2
    got=m.score_batch(x,s)
    assert got['components_all'][0]==pytest.approx(np.log(3)/3)
    assert got['components_replay_rpc'][0]==pytest.approx(np.log(3)/2)
    assert got['raw_replay_rpc_aligned'][0]==1
    assert got['raw_replay_rpc_maxima'][0]==2
    assert got['raw_energy'][0]==2
    assert got['calibration_current_050'][0]==got['components_all'][0]


def test_plain_zscore_uses_noise_maxima_mixture_moments():
    m=api();s={'current':[[2,2,2],[4,4,4]],'history':[[0,0,0]]}
    mean,std=m.zscore_parameters(s)
    np.testing.assert_allclose(mean,[1.5]*3)
    np.testing.assert_allclose(std,[np.sqrt(2.75)]*3)
    got=m.score_batch(np.full((1,2,3),3.),s)
    np.testing.assert_allclose(got['calibration_zscore'],[1.5/np.sqrt(2.75)])


def test_fpr_cutoff_is_noise_only_strict_and_conservative_at_ties():
    m=api();x=np.arange(100.)
    assert m.fpr_cutoff(x,.01)==98
    assert np.sum(x>m.fpr_cutoff(x,.01))==1
    assert m.fpr_cutoff(x,.001)==99
    assert m.fpr_cutoff(np.ones(100),.01)==1
    assert m.fpr_cutoff(np.arange(1000.),.001)==998


@pytest.mark.parametrize('x,alpha',[(np.array([]),.01),(np.array([np.nan]),.01),(np.ones(3),0),(np.ones(3),1)])
def test_invalid_fpr_inputs_fail_closed(x,alpha):
    with pytest.raises(ValueError):api().fpr_cutoff(x,alpha)


def test_single_stage_weighting_falls_back_to_current():
    m=api();s={'current':[[1,1,1],[2,2,2]],'history':[]};x=np.ones((1,2,3))
    np.testing.assert_array_equal(m.tail_evidence(s,x,0),m.tail_evidence(s,x,1))


def test_invalid_reference_and_weight_fail_closed():
    m=api()
    with pytest.raises(ValueError):m.tail_evidence({'current':[[2,2,2],[1,1,1]],'history':[]},np.ones((1,1,3)),.5)
    with pytest.raises(ValueError):m.tail_evidence({'current':[[1,1,1]],'history':[]},np.ones((1,1,3)),1.1)
