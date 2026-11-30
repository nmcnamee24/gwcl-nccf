import numpy as np
import pytest


def test_background_selection_spans_all_sources_and_retains_roles():
    from nccf.preprocess import select_backgrounds
    rows = [dict(label=0, archive=f'bg_{a:02}', start_gps=10000*a+64*i,
                 sample_id=f'{a}_{i}', role=['fit','val','cal','test'][a%4])
            for a in range(64) for i in range(32)]
    selected = select_backgrounds(rows, 500, seed=42)
    assert len(selected) == len({r['sample_id'] for r in selected}) == 500
    assert len({r['archive'] for r in selected}) == 64
    assert {sum(r['archive']==a for r in selected) for a in {r['archive'] for r in rows}} == {7,8}
    assert selected == select_backgrounds(list(reversed(rows)), 500, seed=42)
    assert all(row in rows for row in selected)


def test_interference_maps_preserve_sign_and_energy():
    from nccf.preprocess import interference_views
    a = np.array([[1+2j, 3-1j]])
    positive = interference_views(a,a)
    negative = interference_views(a,-a)
    np.testing.assert_allclose(positive['cross'],2*abs(a)**2)
    np.testing.assert_allclose(negative['cross'],-2*abs(a)**2)
    np.testing.assert_array_equal(positive['logpower'][3],0)
    np.testing.assert_array_equal(negative['logpower'][2],0)
    for result in [positive,negative,interference_views(a,1j*a)]:
        assert result['identity_relative_error'] < 1e-12
    with pytest.raises(ValueError): interference_views(a,np.zeros((2,1)))


def test_native_shift_is_exact_and_does_not_wrap():
    from nccf.preprocess import native_crop
    a=np.arange(100)
    np.testing.assert_array_equal(native_crop(a,20,30,lag=3,sign=-1),-a[23:53])
    with pytest.raises(ValueError):native_crop(a,80,30,lag=-2)
    with pytest.raises(ValueError):native_crop(a,1,30,lag=-3)


def test_complex_transform_commutes_with_combination():
    import pywt
    from nccf.preprocess import interference_views
    rng=np.random.default_rng(12)
    a,b=rng.normal(size=(2,256))
    scales=pywt.frequency2scale('cmor1.5-1.0',np.array([40.,90.])/512)
    transform=lambda x:pywt.cwt(x,scales,'cmor1.5-1.0',sampling_period=1/512,method='fft',precision=12)[0]
    ca,cb=transform(a),transform(b)
    v=interference_views(ca,cb)
    np.testing.assert_allclose(v['logpower'][2],np.log1p(abs(transform(a+b))**2),rtol=2e-6,atol=1e-7)
    np.testing.assert_allclose(v['logpower'][3],np.log1p(abs(transform(a-b))**2),rtol=2e-6,atol=1e-7)


def test_producer_refuses_unallocated_compute(monkeypatch):
    from nccf.reproduce import require_compute as allocation_required
    monkeypatch.delenv('LSB_JOBID',raising=False)
    with pytest.raises(RuntimeError,match='allocation'):allocation_required()
