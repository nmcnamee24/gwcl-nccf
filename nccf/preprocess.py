"""Public-strain acquisition, conditioning, alignment and complex-CWT preprocessing."""
from __future__ import annotations
from nccf.io import sha
from pathlib import Path
import numpy as np
import h5py
from scipy import signal
from gwpy.timeseries import TimeSeries
from gwpy.frequencyseries import FrequencySeries
from collections import defaultdict
import random

def download(row, destination, cap):
    import requests
    if destination.exists():
        raise FileExistsError(destination)
    temp = destination.with_suffix('.part')
    total = 0
    with requests.get(row['url'], stream=True, timeout=(20, 90)) as response:
        response.raise_for_status()  # No automatic retry, including429.
        with temp.open('xb') as stream:
            for block in response.iter_content(1024*1024):
                total += len(block)
                if total > cap:
                    raise ValueError('bounded acquisition cap exceeded')
                stream.write(block)
    if row.get('md5') and sha(temp, 'md5') != row['md5']:
        raise ValueError('official MD5 mismatch')
    temp.rename(destination)
    return dict(url=row['url'], sha256=sha(destination), bytes=total, official_md5=row.get('md5'))

def read_context(paths, detector, start, required):
    if start != int(start):
        raise ValueError('integer common GPS parent required')
    pieces = []; descriptors = []
    for path in paths:
        with h5py.File(path, 'r') as f:
            ds=f['strain/Strain']; a=float(ds.attrs['Xstart'])
            descriptors.append((a,a+len(ds)/4096,Path(path)))
    point=start
    for a,b,path in sorted(descriptors):
        if b <= point or a >= start+32:
            continue
        if a > point:
            raise ValueError('source context gap')
        stop=min(start+32,b)
        with h5py.File(path,'r') as f:
            ds=f['strain/Strain']; meta=f['meta/Detector'][()]
            if isinstance(meta,bytes):meta=meta.decode()
            if meta!=detector or float(ds.attrs['Xspacing'])!=1/4096 or a!=int(a) or stop!=int(stop):
                raise ValueError('detector/native sampling grid mismatch')
            for group,key,nameskey in [('simple','DQmask','DQShortnames'),('injections','Injmask','InjShortnames')]:
                mask=f[f'quality/{group}/{key}']; names=[n.decode() if isinstance(n,bytes) else str(n) for n in f[f'quality/{group}/{nameskey}'][:]]
                spacing=float(mask.attrs.get('Xspacing',1.))
                first=int(point-float(mask.attrs['Xstart'])); length=int(stop-point)
                if spacing!=1 or first<0 or first+length>len(mask):
                    raise ValueError('quality coverage/grid missing')
                values=mask[first:first+length]
                for name in required:
                    if (group=='simple') == name.startswith('NO_'):
                        continue
                    if name not in names or not np.all((values >> names.index(name)) & 1):
                        raise ValueError('quality flag failed/missing: '+name)
            pieces.append(ds[int((point-a)*4096):int((stop-a)*4096)].astype('f8'))
        point=stop
        if point==start+32:
            break
    if point!=start+32:
        raise ValueError('source context gap')
    raw=np.concatenate(pieces)
    if raw.shape!=(32*4096,) or not np.isfinite(raw).all() or raw.std()<=0:
        raise ValueError('invalid full native context')
    return raw

def align_samples(values, times, query):
    """Linear, nonperiodic interpolation, including complex coefficients."""
    values = np.asarray(values)
    if np.iscomplexobj(values):
        return (np.interp(query, times, values.real, left=np.nan, right=np.nan)
                + 1j*np.interp(query, times, values.imag, left=np.nan, right=np.nan))
    return np.interp(query, times, values, left=np.nan, right=np.nan)

def fit_pair(x, y, times, *, center, max_delay, fs):
    """Maximize absolute normalized real overlap on a fixed 0.4s window."""
    mask = (times >= center-.3) & (times < center+.1)
    target = np.asarray(x)[mask]
    if len(target) < 2 or not np.isfinite(target).all() or np.sum(target**2) <= 0:
        raise ValueError('finite nonzero target window required')
    rows = []
    for sample in range(-int(np.floor(max_delay*fs)), int(np.floor(max_delay*fs))+1):
        other = align_samples(y, times, times[mask]+sample/fs)
        denominator = np.sqrt(np.sum(target**2)*np.sum(other**2))
        if not np.isfinite(other).all() or denominator <= 0:
            raise ValueError('lag scan exceeds valid input or has zero energy')
        rows.append((float(np.sum(target*other)/denominator), sample))
    corr, sample = max(rows, key=lambda row: abs(row[0]))
    return dict(lag_seconds=sample/fs, correlation=corr, sign=1 if corr >= 0 else -1,
                lag_at_scan_boundary=abs(sample) == int(np.floor(max_delay*fs)),
                lag_convention='aligned B(t) = B(t + lag); positive means B arrived later')

FS=4096

def highpass(raw):
    raw=np.asarray(raw,dtype=np.float64)
    if raw.shape!=(32*FS,) or not np.isfinite(raw).all() or raw.std()<=0:raise ValueError('finite native32s strain required')
    return signal.sosfiltfilt(signal.butter(4,20,btype='highpass',fs=FS,output='sos'),raw-raw.mean())

def native(raw):
    x=np.asarray(raw,dtype='f8')
    if x.shape!=(32*FS,) or not np.isfinite(x).all() or x.std()<=0:
        raise ValueError('finite nonconstant full32s native parent required')
    return x

def local_psd(raw):
    x=native(raw);spectra=[]
    # Independent interval filtering prevents central samples leaking into the PSD.
    sos=signal.butter(4,20,btype='highpass',fs=FS,output='sos')
    for a,b in [(2,14),(18,30)]:
        part=x[a*FS:b*FS];hp=signal.sosfiltfilt(sos,part-part.mean())[FS:-FS]
        f,p=signal.welch(hp,fs=FS,window='hann',nperseg=4*FS,noverlap=2*FS,average='median')
        spectra.append(p)
    return f,np.mean(spectra,axis=0)

def fir_condition(raw,psd_f,psd):
    x=native(raw);f=np.asarray(psd_f,dtype='f8');p=np.asarray(psd,dtype='f8')
    if f.shape!=p.shape or f.ndim!=1 or len(f)<2 or not np.isfinite(f).all() or not np.isfinite(p).all() or np.any(p<0) or np.any(np.diff(f)<=0) or f[0]!=0 or f[-1]!=FS/2:
        raise ValueError('finite full-band PSD grid required')
    band=(f>=30)&(f<=400)
    if not band.any() or np.median(p[band])<=0:raise ValueError('positive in-band PSD required')
    floor=max(float(np.median(p[band]))*1e-6,np.finfo(float).tiny)
    grid=np.fft.rfftfreq(len(x),1/FS)
    # Match baseline power interpolation/floor before giving ASD to GWpy.
    asd=FrequencySeries(np.sqrt(np.maximum(np.interp(grid,f,p),floor)),f0=0,df=1/32)
    white=TimeSeries(highpass(x),sample_rate=FS,t0=0).whiten(asd=asd,fduration=2,highpass=20,window='hann',detrend='constant')
    out=signal.sosfiltfilt(signal.butter(4,400,btype='lowpass',fs=FS,output='sos'),white.value)
    if out.shape!=(32*FS,) or not np.isfinite(out).all():raise ValueError('invalid FIR-conditioned parent')
    return out

def select_backgrounds(rows, count=500, seed=42):
    groups = defaultdict(list)
    for row in rows:
        if row['label'] == 0:
            groups[row['archive']].append(row)
    names = sorted(groups, key=lambda name: min(r['start_gps'] for r in groups[name]))
    if not names or count < len(names):
        raise ValueError('at least one interval per source archive required')
    base, extra = divmod(count, len(names))
    rng = random.Random(seed)
    larger = set(rng.sample(names, extra))
    result = []
    for name in names:
        candidates = sorted(groups[name], key=lambda r: (r['start_gps'], r['sample_id']))
        needed = base + (name in larger)
        if len(candidates) < needed:
            raise ValueError('insufficient intervals in source archive')
        result.extend(rng.sample(candidates, needed))
    return sorted(result, key=lambda r: (r['start_gps'], r['sample_id']))

def native_crop(values, offset, length=4096, *, lag=0, sign=1):
    x = np.asarray(values)
    if any(not isinstance(v, (int, np.integer)) for v in [offset, length, lag]):
        raise ValueError('integer native ticks required')
    if sign not in (-1, 1) or length < 1 or offset < 0 or offset+length > x.shape[-1]:
        raise ValueError('invalid unshifted crop or polarity')
    start = offset + lag
    if start < 0 or start+length > x.shape[-1]:
        raise ValueError('shift exceeds noncircular context')
    return sign*x[..., start:start+length]

def interference_views(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or a.ndim != 2 or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('matched finite F x T complex coefficients required')
    pa, pb = abs(a)**2, abs(b)**2
    cross = 2*np.real(a*np.conj(b))
    plus, minus = abs(a+b)**2, abs(a-b)**2
    total = pa+pb
    scale = max(float(total.max()), np.finfo(float).tiny)
    error = max(float(abs(plus-total-cross).max()), float(abs(minus-total+cross).max()))/scale
    return dict(logpower=np.log1p(np.stack([pa, pb, plus, minus])).astype('f4'),
                cross=cross.astype('f4'), identity_relative_error=error,
                coherent_fraction=float(cross.sum(dtype='f8')/max(total.sum(dtype='f8'), np.finfo(float).tiny)))

def process_row(row, paths, cfg, direct_check=False):
    import numpy as np
    import pywt
    from scipy import signal
    pass
    pass
    pass
    pass
    fs=cfg['sample_rate_hz'];g=row['crop_geometry'];offset=g['offset_samples']
    raw=np.stack([read_context([paths[n] for n in row['source_files'][d]],d,row['start_gps'],cfg['required_flags'])
                  for d in ['H1','L1']])
    white=[];psd=[];psd_f=None
    for detector in raw:
        psd_f,p=local_psd(detector);psd.append(p)
        white.append(fir_condition(detector,psd_f,p))
    white=np.stack(white)
    band=signal.sosfiltfilt(signal.butter(4,[35,350],fs=fs,btype='bandpass',output='sos'),white,axis=-1)
    # Work in parent-relative coordinates to avoid floating GPS interpolation errors.
    center=(offset+fs//2)/fs
    times=np.arange(32*fs)/fs
    fit=fit_pair(band[0],band[1],times,center=center,max_delay=.01,fs=fs)
    lag=round(fit['lag_seconds']*fs);polarity=fit['sign']
    frequencies=np.geomspace(20,400,cfg['frequency_rows'])
    scales=pywt.frequency2scale(cfg['wavelet'],frequencies/fs)
    def transform(x):
        c,actual=pywt.cwt(x,scales,cfg['wavelet'],sampling_period=1/fs,method='fft',precision=cfg['cwt_precision'])
        np.testing.assert_allclose(actual,frequencies,rtol=1e-12,atol=1e-10)
        return c
    hfull=transform(white[0]);lfull=transform(white[1])
    h=native_crop(hfull,offset);l=native_crop(lfull,offset)
    aligned=native_crop(lfull,offset,lag=lag,sign=polarity)
    versions=[interference_views(h,l),interference_views(h,aligned)]
    if max(v['identity_relative_error'] for v in versions)>1e-12:
        raise ValueError('complex interference identity failed')
    linearity=None
    if direct_check:
        shifted=np.zeros_like(white[1])
        a=max(0,-lag);b=min(len(shifted),len(shifted)-lag)
        shifted[a:b]=polarity*white[1,a+lag:b+lag]
        direct=native_crop(transform(white[0]+shifted),offset)
        error=float(abs(direct-(h+aligned)).max()/max(float(abs(h+aligned).max()),1e-12))
        if error>1e-8:raise ValueError('direct transform of combined strain differs')
        linearity=dict(relative_max_error=error,status='passed',operation='CWT(whiteH+alignedWhiteL) vs CWT(H)+alignedCWT(L)')
    return dict(raw=raw[:,offset:offset+fs],
        conditioned=np.stack([white[0,offset:offset+fs],white[1,offset:offset+fs],native_crop(white[1],offset,lag=lag,sign=polarity)]).astype('f4'),
        coefficients=np.stack([h,l,aligned]).astype('c8'),
        logpower=np.stack([v['logpower'] for v in versions]),
        cross=np.stack([v['cross'] for v in versions]),psd=np.stack(psd),psd_f=psd_f,
        fit=dict(fit,lag_samples=lag,fit_center_parent_seconds=center),
        summary=[{k:v[k] for k in ['identity_relative_error','coherent_fraction']} for v in versions],
        direct_check=linearity)
