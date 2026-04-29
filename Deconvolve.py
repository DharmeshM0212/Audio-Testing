import numpy as np


EPS = 1e-12


def next_pow2(n: int) -> int:
    return 1 if n <= 1 else 1 << (int(n - 1).bit_length())


def segment_indices(fs, sweep_len, gap_sec=0.20, pad_sec=0.03):
    """
    Compute sample indices for a sequential playback pattern:
        [ Left sweep ] [ gap ] [ Right sweep ]

    Parameters
    ----------
    fs : int
        Sample rate
    sweep_len : int
        Length of one ESS sweep in samples
    gap_sec : float
        Silence gap duration between sweeps
    pad_sec : float
        Extra padding before/after each segment to preserve room tail / delay

    Returns
    -------
    dict with keys:
        L, GAP, R
    where each value is a tuple (start, end)
    """
    gap_len = int(round(gap_sec * fs))
    pad = int(round(pad_sec * fs))

    l0 = 0
    l1 = sweep_len
    g0 = l1
    g1 = g0 + gap_len
    r0 = g1
    r1 = r0 + sweep_len

    return {
        "L": (max(0, l0 - pad), l1 + pad),
        "GAP": (max(0, g0 - pad), g1 + pad),
        "R": (max(0, r0 - pad), r1 + pad),
        "meta": {
            "gap_len": gap_len,
            "pad": pad,
            "nominal_total_len": r1,
        },
    }


def _clip_range(start, end, n):
    start = max(0, int(start))
    end = min(int(end), n)
    if end < start:
        end = start
    return start, end


def extract_segments(x, fs, sweep_len, gap_sec=0.20, pad_sec=0.03):
    """
    Extract left sweep, gap, and right sweep regions from a sequential recording.

    Returns
    -------
    dict with keys:
        'L', 'GAP', 'R', 'ranges'
    """
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    idx = segment_indices(fs, sweep_len, gap_sec=gap_sec, pad_sec=pad_sec)

    out = {}
    for key in ["L", "GAP", "R"]:
        s, e = _clip_range(*idx[key], len(x))
        out[key] = x[s:e].copy()

    out["ranges"] = {k: _clip_range(*idx[k], len(x)) for k in ["L", "GAP", "R"]}
    return out


def deconvolve(x, inv_sweep, remove_dc=True, normalize=False):
    """
    FFT-based deconvolution of a recorded ESS response with an inverse sweep.

    Parameters
    ----------
    x : array_like
        Recorded signal segment
    inv_sweep : array_like
        Inverse ESS filter
    remove_dc : bool
        Remove mean before deconvolution
    normalize : bool
        If True, peak-normalize the result for visualization/debug.
        Keep False for measurement correctness.

    Returns
    -------
    ir : np.ndarray
        Deconvolved impulse response
    """
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    inv_sweep = np.asarray(inv_sweep, dtype=np.float32).reshape(-1)

    if remove_dc:
        x = x - np.mean(x)

    nfft = next_pow2(len(x) + len(inv_sweep) - 1)
    X = np.fft.rfft(x, n=nfft)
    Hinv = np.fft.rfft(inv_sweep, n=nfft)
    ir = np.fft.irfft(X * Hinv, n=nfft)

    # Keep the physically relevant linear convolution portion
    ir = ir[: len(x) + len(inv_sweep) - 1].astype(np.float32)

    if normalize:
        peak = np.max(np.abs(ir)) + EPS
        ir = ir / peak

    return ir.astype(np.float32)


def deconvolve_and_trim(
    x,
    inv_sweep,
    keep_sec,
    fs,
    offset_sec=0.0,
    remove_dc=True,
    normalize=False,
):
    """
    Deconvolve and retain only the first part of the IR for downstream analysis.

    Parameters
    ----------
    x : array_like
        Recorded signal segment
    inv_sweep : array_like
        Inverse ESS
    keep_sec : float
        Duration of IR to keep after trimming start offset
    fs : int
        Sample rate
    offset_sec : float
        Skip this much time at the front of the deconvolved IR
    remove_dc : bool
        Remove mean before deconvolution
    normalize : bool
        Optional peak normalization for debug/plots only

    Returns
    -------
    ir_trim : np.ndarray
    """
    ir = deconvolve(
        x,
        inv_sweep,
        remove_dc=remove_dc,
        normalize=normalize,
    )

    start = int(round(offset_sec * fs))
    stop = start + int(round(keep_sec * fs))

    start = max(0, start)
    stop = min(len(ir), stop)

    if stop <= start:
        return np.zeros(1, dtype=np.float32)

    return ir[start:stop].copy().astype(np.float32)