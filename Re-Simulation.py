import numpy as np
import soundfile as sf
from pathlib import Path
from Simulation import simulate_playback

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    (root / "HEAD-TEST"/ "out").mkdir(parents=True, exist_ok=True)
    fs = 48000

    sweep = sf.read(str(root /"HEAD-TEST"/ "signals" / "ess_48k.wav"), dtype='float32')[0]
    N = len(sweep)
    gap = int(0.25 * fs)

    L_track = np.concatenate([sweep, np.zeros(gap, dtype=np.float32), np.zeros(N, dtype=np.float32)])
    R_track = np.concatenate([np.zeros(N, dtype=np.float32), np.zeros(gap, dtype=np.float32), sweep])

    defects = {
        # keep or tweak defects to test detection:
        "delay_ms_R": 15.0,
        "tilt_db_per_oct_R": -2.0,
        "crosstalk_db": -35.0,
        "distortion_k_R": 0.05
    }

    rec = simulate_playback(
        record_len=len(L_track),
        fs=fs,
        sweep_L=L_track,
        sweep_R=R_track,
        absorption=0.5,
        max_order=6,
        bg_noise_db=-25,
        defects=defects
    )

    sf.write(str(root / "HEAD-TEST"/  "out" / "seq_mic_L.wav"), rec[0], fs)
    sf.write(str(root / "HEAD-TEST"/ "out" / "seq_mic_R.wav"), rec[1], fs)
    print("Saved: out/seq_mic_L.wav, out/seq_mic_R.wav")