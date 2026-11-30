"""Small rolling-window and chronological-reference contracts."""
import importlib
import numpy as np
import pytest


def api():
    try:return importlib.import_module('nccf.window_ablation')
    except ModuleNotFoundError:
        try:return importlib.import_module('nccf_window_ablation')
        except ModuleNotFoundError:pytest.fail('Window ablation implementation missing')


@pytest.mark.parametrize('width',[1,3,8])
def test_rolling_trace_matches_direct_windows(width):
    x=np.arange(48.).reshape(2,8,3)
    expected=np.stack([x[:,j:j+width].mean(1) for j in range(9-width)],axis=1)
    np.testing.assert_allclose(api().rolling_trace(x,width),expected)


def test_reference_fits_current_and_history_separately():
    x=np.array([[4,3,2],[1,7,5],[2,1,3]],float)
    s=api().fit_reference(x,np.array([0,1,1]),1)
    assert s['current']==[[1.,1.,3.],[2.,7.,5.]]
    assert s['history']==[[4.,3.,2.]]
    with pytest.raises(ValueError):api().fit_reference(x,np.array([0,1,2]),1)


def test_missing_current_and_invalid_window_fail_closed():
    with pytest.raises(ValueError):api().fit_reference(np.ones((2,3)),np.zeros(2),1)
    with pytest.raises(ValueError):api().rolling_trace(np.ones((1,4,3)),5)
    with pytest.raises(ValueError):api().rolling_trace(np.full((1,4,3),np.nan),2)


def test_relocated_input_requires_original_digest(tmp_path):
    # A relocated copy may change its path, never its identity.
    import hashlib
    m=api();original='/tmp/old/input.npy';copy=tmp_path/'copy.npy';copy.write_bytes(b'bound input')
    digest=hashlib.sha256(copy.read_bytes()).hexdigest()
    assert m.bound_path(original,digest,{original:str(copy)})==copy
    copy.write_bytes(b'changed')
    with pytest.raises(ValueError):m.bound_path(original,digest,{original:str(copy)})
