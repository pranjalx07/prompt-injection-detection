"""
Spectral (FFT / DWT) features of the DistilBERT token-embedding sequence.

Copied unchanged from "prompt_injection_hybrid_spectral_colab_(1).ipynb"
(cell [spectral]) so the hybrid model sees exactly the features it was designed on.

Per prompt, the token embeddings become 4 one-dimensional signals
(consecutive-token similarity, similarity to the prompt mean, similarity to [CLS],
embedding norm). Each signal is resampled to N_POINTS and summarised by an FFT
magnitude spectrum + spectral statistics, plus Haar wavelet band energies.
"""
import numpy as np

import config

try:
    import pywt
except Exception:  # pragma: no cover
    pywt = None

N_POINTS = config.N_POINTS
SIG_NAMES = ["cos_prev", "cos_mean", "cos_cls", "norm"]
N_BINS = N_POINTS // 2
STAT_NAMES = ["mean", "std", "min", "max", "log_energy", "centroid", "entropy",
              "flatness", "dominant", "peak_ratio", "zmax", "spike_frac"]
DWT_NAMES = ["e_approx", "e_d3", "e_d2", "e_d1", "wav_entropy"]
HANN = np.hanning(N_POINTS).astype(np.float32)
DWT_ON = bool(config.USE_DWT and pywt is not None)


def _resample(x, n=N_POINTS):
    x = np.asarray(x, dtype=np.float64)
    if len(x) == 1:
        return np.full(n, x[0])
    return np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(x)), x)


def signals_from_tokens(tok, cls_vec):
    # four 1-D signals along the token sequence
    t = tok.astype(np.float32)
    nrm = np.linalg.norm(t, axis=1) + 1e-8
    u = t / nrm[:, None]
    m = t.mean(0)
    m_u = m / (np.linalg.norm(m) + 1e-8)
    c_u = cls_vec / (np.linalg.norm(cls_vec) + 1e-8)
    cos_prev = (u[1:] * u[:-1]).sum(1) if len(u) > 1 else np.zeros(1, np.float32)
    return [cos_prev, u @ m_u, u @ c_u, nrm]


def fft_features(x_raw):
    x = _resample(x_raw)
    mu, sd = float(x.mean()), float(x.std())
    mag = np.abs(np.fft.rfft((x - mu) * HANN)) / N_POINTS
    mag_b = mag[1:N_BINS + 1]                       # drop the DC component (the mean is a separate stat)
    p = mag_b ** 2
    ps = float(p.sum()) + 1e-12
    pn = p / ps
    k = np.arange(1, N_BINS + 1) / N_BINS
    centroid = float((k * pn).sum())
    entropy = float(-(pn * np.log(pn + 1e-12)).sum() / np.log(N_BINS))
    flat = float(np.exp(np.mean(np.log(p + 1e-12))) / (p.mean() + 1e-12))
    dom = float(k[np.argmax(p)])
    peak = float(mag_b.max() / (mag_b.mean() + 1e-12))
    xs = np.asarray(x_raw, dtype=np.float64)
    if len(xs) > 2 and xs.std() > 1e-8:             # spike statistics on the original-length signal
        z = (xs - xs.mean()) / xs.std()
        zmax, spike = float(np.abs(z).max()), float((z > 2).mean())
    else:
        zmax, spike = 0.0, 0.0
    stats = [mu, sd, float(x.min()), float(x.max()), float(np.log(ps)), centroid, entropy, flat, dom, peak, zmax, spike]
    return np.concatenate([np.log(mag_b + 1e-6), stats])


def dwt_features(x_raw):
    x = _resample(x_raw)
    coeffs = pywt.wavedec(x - x.mean(), "haar", level=3)      # [cA3, cD3, cD2, cD1]
    e = np.array([np.sum(c ** 2) for c in coeffs])
    rel = e / (e.sum() + 1e-12)
    ent = float(-(rel * np.log(rel + 1e-12)).sum() / np.log(len(rel)))
    return np.concatenate([rel, [ent]])


def spectral_from_hidden(h):
    # h: (n_tokens, hidden) hidden states of ONE prompt, with [CLS] first and [SEP] last
    tok = h[1:-1] if len(h) >= 4 else h
    sigs = signals_from_tokens(tok, h[0].astype(np.float32))
    fft = np.concatenate([fft_features(s) for s in sigs]).astype(np.float32)
    dwt = (np.concatenate([dwt_features(s) for s in sigs]).astype(np.float32) if DWT_ON
           else np.zeros(0, np.float32))
    return fft, dwt


FFT_NAMES = [f"{s}_{k}" for s in SIG_NAMES for k in [f"bin{b}" for b in range(1, N_BINS + 1)] + STAT_NAMES]
DWT_ALL = [f"{s}_{k}" for s in SIG_NAMES for k in DWT_NAMES] if DWT_ON else []
# time-domain statistics of the signals vs frequency-domain features (FFT bins and spectral shape)
TIME_KEYS = ["mean", "std", "min", "max", "zmax", "spike_frac"]
TIME_NAMES = {f"{s}_{k}" for s in SIG_NAMES for k in TIME_KEYS}
T_COLS = [i for i, n in enumerate(FFT_NAMES) if n in TIME_NAMES]
F_COLS = [i for i, n in enumerate(FFT_NAMES) if n not in TIME_NAMES]
FREQ_NAMES = [FFT_NAMES[i] for i in F_COLS]

# Feature layout of the hybrid "Fine-tuned logit + frequency (FFT + DWT)":
#   [ftlogit (1), len (3: log1p char_len, word_len, n_tokens), freq (88), dwt (20)]
HYBRID_FEATURE_NAMES = (["ft_logit", "log_char_len", "log_word_len", "log_n_tokens"]
                        + FREQ_NAMES + DWT_ALL)
