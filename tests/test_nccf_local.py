"""Synthetic contracts for the experimental local-evidence NCCF pilot."""
import numpy as np
import pytest
try:
    from nccf.scoring import window_trace, evidence, pool_scores, ConditionalLocal
except ImportError:
    from nccf_local import window_trace, evidence, pool_scores, ConditionalLocal


def test_window_trace_preserves_time_and_averages_support():
    # Catch an off-by-one window or reduction across time before localization.
    x=np.broadcast_to(np.arange(8.),(1,2,8)).copy()
    np.testing.assert_allclose(window_trace(x,start=1,stop=7,width=3),[[2,3,4,5]])


def test_upper_tail_ties_and_current_history_mass():
    state={'current':[[2.,2.,2.],[4.,4.,4.]],'history':[[1.,1.,1.]]}
    actual=evidence(state,np.array([[[2.,4.,5.]]]))
    np.testing.assert_allclose(actual,[[[-np.log(.625),-np.log(.4375),-np.log(.25)]]])


def test_separated_peaks_do_not_count_as_aligned_agreement():
    state={'current':[[0.,0.,0.],[1.,1.,1.]],'history':[]}
    traces=np.eye(3)[None]*2
    got=pool_scores(traces,state)
    assert got['original'][0]==pytest.approx(np.log(3))
    assert got['aligned'][0]==pytest.approx(np.log(3)/3)
    together=np.zeros((1,3,3));together[:,1,:]=2
    assert pool_scores(together,state)['aligned'][0]==pytest.approx(np.log(3))


def test_shared_permutation_preserves_aligned_pooling():
    rng=np.random.default_rng(3);x=rng.random((2,9,3))
    state={'current':[[.1,.2,.3],[.5,.6,.7]],'history':[]}
    a=pool_scores(x,state);b=pool_scores(x[:,[5,2,8,1,6,3,0,4,7]],state)
    np.testing.assert_array_equal(a['aligned'],b['aligned'])
    assert np.all(a['aligned']<=a['original']+1e-14)


def test_conditional_fit_is_chronological_and_noise_only_interface():
    rng=np.random.default_rng(4);x=rng.random((8,9,3));ids=np.array([0]*4+[1]*4)
    model=ConditionalLocal.fit(x,ids,1,bins=2,stride=2,minimum=2)
    q=model.score(x)
    assert q.shape==(8,9,2) and np.isfinite(q).all() and (q>=0).all()
    np.testing.assert_array_equal(ConditionalLocal.from_state(model.state()).score(x),q)
    with pytest.raises(ValueError):ConditionalLocal.fit(x,ids,0)
    with pytest.raises(ValueError):ConditionalLocal.fit(x,np.ones(8),1)


def test_conditional_energy_context_distinguishes_expected_large_errors():
    # Same neural error is normal at high energy and unusual at low energy.
    x=np.array([[[0,1,1],[0,1,1]],[[0,1,1],[0,1,1]],
                [[10,10,10],[10,10,10]],[[10,10,10],[10,10,10]]],float)
    model=ConditionalLocal.fit(x,np.zeros(4),0,bins=2,stride=1,minimum=1)
    q=model.score(np.array([[[0,10,10],[10,10,10]]],float))
    assert (q[0,0]>q[0,1]).all()


@pytest.mark.parametrize('x',[np.empty((0,2,3)),np.full((1,2,3),np.nan),-np.ones((1,2,3))])
def test_invalid_trace_input_is_rejected(x):
    with pytest.raises(ValueError):pool_scores(x,{'current':[[1,1,1]],'history':[]})


def test_historical_and_canonical_score_keys_preserve_the_control_values():
    try:from nccf.scoring import control_column
    except ImportError:from nccf_local import control_column
    expected=np.array([.5,1.5])
    np.testing.assert_array_equal(control_column({'rank_average':expected}),expected)
    np.testing.assert_array_equal(control_column({'nccf':expected}),expected)
    with pytest.raises(ValueError):control_column({'energy':expected})
