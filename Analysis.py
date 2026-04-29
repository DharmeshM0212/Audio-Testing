import numpy as np
import soundfile as sf
from pathlib import Path
import matplotlib.pyplot as plt

def find_latency_ms(ir, fs, search_len_ms=50):
    N = int(search_len_ms * 1e-3 * fs)
    window = ir[:max(N, 1)]
    idx = np.argmax(np.abs(window))
    return (idx / fs) * 1000.0, idx

def mag_db(x):
    return 20*np.log10(np.maximum(np.abs(x), 1e-12))

def smooth_mag_db(magdB, win=9):
    if win <= 1: return magdB
    k = win//2
    out = np.copy(magdB)
    for i in range(len(magdB)):
        a = max(0, i-k)
        b = min(len(magdB), i+k+1)
        out[i] = np.median(magdB[a:b])
    return out

def freq_response_from_ir(ir, fs, ir_win_ms=20.0):
    N = int(ir_win_ms * 1e-3 * fs)
    N = min(N, len(ir))
    w = np.hanning(N)
    X = np.fft.rfft(ir[:N] * w, n=4096)
    freqs = np.fft.rfftfreq(4096, d=1.0/fs)
    mag = mag_db(X)
    return freqs, smooth_mag_db(mag, win=9)

def crosstalk_db(main_ir, leak_ir):
    def energy(x, N=2048):
        N = min(N, len(x))
        return np.sum(x[:N]**2) + 1e-12
    e_main = energy(main_ir)
    e_leak = energy(leak_ir)
    return 10*np.log10(e_leak / e_main)

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    fs = 48000

    IR_micL_from_L = np.load(root/"HEAD-TEST"/"out" / "IR_micL_from_L.npy")
    IR_micL_from_R = np.load(root/"HEAD-TEST"/"out" / "IR_micL_from_R.npy")
    IR_micR_from_L = np.load(root/"HEAD-TEST"/"out" / "IR_micR_from_L.npy")
    IR_micR_from_R = np.load(root/"HEAD-TEST"/"out" / "IR_micR_from_R.npy")

    latL_ms, idxL = find_latency_ms(IR_micL_from_L, fs)
    latR_ms, idxR = find_latency_ms(IR_micR_from_R, fs)
    interaural_latency_ms = latR_ms - latL_ms

    fL, FR_L = freq_response_from_ir(IR_micL_from_L, fs)
    fR, FR_R = freq_response_from_ir(IR_micR_from_R, fs)

    def ref_norm(freqs, magdB, ref_hz=1000.0):
        idx = np.argmin(np.abs(freqs - ref_hz))
        return magdB - magdB[idx]
    FR_Ln = ref_norm(fL, FR_L)
    FR_Rn = ref_norm(fR, FR_R)

    def band_avg(freqs, magdB, lo=(100,500), hi=(4000,12000)):
        lo_mask = (freqs>=lo[0]) & (freqs<=lo[1])
        hi_mask = (freqs>=hi[0]) & (freqs<=hi[1])
        return np.mean(magdB[lo_mask]), np.mean(magdB[hi_mask])
    L_lo, L_hi = band_avg(fL, FR_Ln)
    R_lo, R_hi = band_avg(fR, FR_Rn)
    tilt_diff_db = (R_hi - R_lo) - (L_hi - L_lo)  # R tilt minus L tilt

    xt_L_from_R_db = crosstalk_db(IR_micL_from_L, IR_micL_from_R)  # leak into left mic when right plays
    xt_R_from_L_db = crosstalk_db(IR_micR_from_R, IR_micR_from_L)  # leak into right mic when left plays

    PASS_LAT_MS = 5.0          # |R-L| latency less than 5 ms
    PASS_TILT_DB = 3.0         # |tilt difference| less than 3 dB
    PASS_XT_DB = -25.0         # crosstalk better than -25 dB (i.e., < -25 dB)

    pass_latency = abs(interaural_latency_ms) <= PASS_LAT_MS
    pass_tilt = abs(tilt_diff_db) <= PASS_TILT_DB
    pass_xt = (xt_L_from_R_db <= PASS_XT_DB) and (xt_R_from_L_db <= PASS_XT_DB)
    passed = pass_latency and pass_tilt and pass_xt

    print("\n=== QC SUMMARY ===")
    print(f"Latency L (ms): {latL_ms:.2f}   R (ms): {latR_ms:.2f}   R-L: {interaural_latency_ms:.2f} ms  -> {'PASS' if pass_latency else 'FAIL'}")
    print(f"Tilt diff between ears (dB): {tilt_diff_db:.2f}  -> {'PASS' if pass_tilt else 'FAIL'}")
    print(f"Crosstalk (L<=R path) dB: {xt_L_from_R_db:.2f}   (R<=L path) dB: {xt_R_from_L_db:.2f}  -> {'PASS' if pass_xt else 'FAIL'}")
    print(f"\nOVERALL: {'PASS' if passed else 'FAIL'}")

    (root/"HEAD-TEST"/"out").mkdir(parents=True, exist_ok=True)
    plt.figure()
    plt.semilogx(fL, FR_Ln, label="Left FR (norm @1k)")
    plt.semilogx(fR, FR_Rn, label="Right FR (norm @1k)")
    plt.grid(True, which='both')
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Magnitude (dB, normalized)")
    plt.title("Per-Ear Frequency Response (Normalized @1 kHz)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(root/"HEAD-TEST"/"out" / "freq_response.png", dpi=140)

    t = np.arange(len(IR_micL_from_L))/fs*1000
    plt.figure()
    ms30 = int(0.03*fs)
    plt.plot(t[:ms30], IR_micL_from_L[:ms30], label="IR micL<-Left")
    plt.plot(t[:ms30], IR_micR_from_R[:ms30], label="IR micR<-Right")
    plt.xlabel("Time (ms)")
    plt.ylabel("Amplitude (norm)")
    plt.title("Early Impulse Responses (first 30 ms)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(root/"HEAD-TEST"/"out" / "impulses_early.png", dpi=140)

    print("Saved: out/freq_response.png, out/impulses_early.png\n")
