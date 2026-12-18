"""
Versioned Feature Extraction Schemas (Kotlin-parity V1 + Candidate V2/V3 Time, Frequency & Orientation-Normalized Features).
"""
import math
from typing import Dict, List, Tuple
import numpy as np

SCHEMA_V1_NAME = "v1_10d"
SCHEMA_V1_FEATURES = [
    "rms", "std_dev", "variance", "peak_accel", "peak_to_peak",
    "signal_energy", "skewness", "kurtosis", "gyro_rms", "mean_speed",
]

SCHEMA_V2_NAME = "v2_20d_full"
SCHEMA_V2_FEATURES = SCHEMA_V1_FEATURES + [
    "zcr", "crest_factor", "mad", "median_ad", "signal_entropy", "jerk_rms",
    "dom_freq_hz", "spectral_centroid_hz", "spectral_entropy", "band_energy_high",
]

SCHEMA_V3_NAME = "v3_orient_fusion"
SCHEMA_V3_FEATURES = SCHEMA_V2_FEATURES + [
    "vert_rms", "horiz_rms", "vert_peak", "gyro_peak",
]


def _shannon_entropy(x: np.ndarray, bins: int = 12) -> float:
    if len(x) < 2 or float(np.ptp(x)) < 1e-12:
        return 0.0
    hist, _ = np.histogram(x, bins=bins)
    probs = hist[hist > 0].astype(np.float64) / float(len(x))
    return float(-np.sum(probs * np.log2(probs)) / math.log2(bins))


def extract_windows_from_trip(
    acc_g: np.ndarray,
    gyr_rads: np.ndarray,
    speed_ms: np.ndarray,
    y_bin: np.ndarray = None,
    y_tag: np.ndarray = None,
    window_size: int = 20,
    step_size: int = 10,
    fs: float = 20.0,
    center_linear: bool = True,
    defect_min_samples: int = 2,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns (X_v3 [N, 24], win_y_bin [N], win_y_tag [N], win_speed [N]).
    All subsets (V1, V2, V3) are exact column slices of X_v3 so comparisons share identical windows.
    """
    n = len(acc_g)
    if n < window_size:
        return np.zeros((0, len(SCHEMA_V3_FEATURES))), np.zeros(0, dtype=np.int32), np.array([]), np.zeros(0)

    starts = list(range(0, n - window_size + 1, step_size))
    m = len(starts)
    X = np.zeros((m, len(SCHEMA_V3_FEATURES)), dtype=np.float64)
    out_bin = np.zeros(m, dtype=np.int32)
    out_tag = np.empty(m, dtype=object)
    out_spd = np.zeros(m, dtype=np.float64)

    hann = np.hanning(window_size)
    freqs = np.fft.rfftfreq(window_size, d=1.0 / fs)
    high_mask = freqs >= 2.5

    for idx, s in enumerate(starts):
        e = s + window_size
        sl_acc = acc_g[s:e]
        raw_mag = np.linalg.norm(sl_acc, axis=1)
        mean_mag = float(np.mean(raw_mag))
        dyn = (raw_mag - mean_mag) if center_linear else raw_mag
        dyn_mean = float(np.mean(dyn))

        rms = float(np.sqrt(np.mean(dyn * dyn)))
        var = float(np.mean((dyn - dyn_mean) ** 2))
        std = float(math.sqrt(max(0.0, var)))
        peak = float(np.max(np.abs(dyn)))
        p2p = float(np.max(dyn) - np.min(dyn))
        energy = float(np.mean(dyn * dyn))

        if std > 1e-9:
            z = (dyn - dyn_mean) / std
            skew = float(np.mean(z ** 3))
            kurt = float(np.mean(z ** 4) - 3.0)
        else:
            skew = 0.0
            kurt = 0.0

        sl_gyr = gyr_rads[s:e]
        gyr_mag_sq = np.sum(sl_gyr * sl_gyr, axis=1)
        gyro_rms = float(np.sqrt(np.mean(gyr_mag_sq)))
        gyro_peak = float(np.sqrt(np.max(gyr_mag_sq)))
        mean_spd = float(np.mean(speed_ms[s:e]))

        # V2 Time-domain
        signs = dyn >= dyn_mean
        zcr = float(np.sum(signs[1:] != signs[:-1])) / float(window_size - 1)
        crest = peak / max(rms, 1e-6)
        mad = float(np.mean(np.abs(dyn - dyn_mean)))
        med = float(np.median(dyn))
        median_ad = float(np.median(np.abs(dyn - med)))
        sig_ent = _shannon_entropy(dyn)
        jerk = np.diff(dyn) * fs
        jerk_rms = float(np.sqrt(np.mean(jerk * jerk))) if len(jerk) > 0 else 0.0

        # V2 Frequency-domain
        centered_dyn = dyn - dyn_mean
        spec = np.abs(np.fft.rfft(centered_dyn * hann))
        psd = spec * spec
        psd_no_dc = psd.copy()
        if len(psd_no_dc) > 0:
            psd_no_dc[0] = 0.0
        psd_sum = float(np.sum(psd_no_dc))
        if psd_sum > 1e-12:
            dom_freq = float(freqs[int(np.argmax(psd_no_dc))])
            spec_centroid = float(np.sum(freqs * psd_no_dc) / psd_sum)
            p_norm = psd_no_dc[psd_no_dc > 0] / psd_sum
            spec_ent = float(-np.sum(p_norm * np.log2(p_norm)) / max(1.0, math.log2(len(psd_no_dc))))
            band_high = float(np.sum(psd_no_dc[high_mask]) / psd_sum)
        else:
            dom_freq = 0.0
            spec_centroid = 0.0
            spec_ent = 0.0
            band_high = 0.0

        # V3 Orientation-independent gravity-axis projection (3D vector decomposition)
        g_vec = np.mean(sl_acc, axis=0)
        g_norm = float(np.linalg.norm(g_vec))
        dyn_3d = sl_acc - g_vec
        if g_norm > 0.1:
            g_hat = g_vec / g_norm
            vert_sig = dyn_3d @ g_hat
            horiz_vec = dyn_3d - np.outer(vert_sig, g_hat)
            vert_rms = float(np.sqrt(np.mean(vert_sig * vert_sig)))
            vert_peak = float(np.max(np.abs(vert_sig)))
            horiz_rms = float(np.sqrt(np.mean(np.sum(horiz_vec * horiz_vec, axis=1))))
        else:
            vert_rms = rms
            vert_peak = peak
            horiz_rms = 0.0

        X[idx] = [
            rms, std, var, peak, p2p, energy, skew, kurt, gyro_rms, mean_spd,
            zcr, crest, mad, median_ad, sig_ent, jerk_rms,
            dom_freq, spec_centroid, spec_ent, band_high,
            vert_rms, horiz_rms, vert_peak, gyro_peak,
        ]
        out_spd[idx] = mean_spd

        if y_bin is not None:
            w_bin = y_bin[s:e]
            anom_cnt = int(np.sum(w_bin))
            out_bin[idx] = 1 if anom_cnt >= defect_min_samples else 0
            if y_tag is not None:
                if out_bin[idx] == 1:
                    tags_pos = [str(t) for t, b in zip(y_tag[s:e], w_bin) if b == 1]
                    out_tag[idx] = max(set(tags_pos), key=tags_pos.count)
                else:
                    # Preserve driving context label if Turn/BusStop dominates normal window
                    tags_norm = [str(t) for t in y_tag[s:e]]
                    if any(t == "Turn" for t in tags_norm):
                        out_tag[idx] = "Turn"
                    elif any(t == "BusStop" for t in tags_norm):
                        out_tag[idx] = "BusStop"
                    else:
                        out_tag[idx] = "Normal"

    return X, out_bin, out_tag, out_spd


def select_feature_subset(X_v3: np.ndarray, mode: str) -> Tuple[np.ndarray, List[str]]:
    """Named feature sets for clean ablation comparisons."""
    if mode == "v1_10d":
        return X_v3[:, :10], SCHEMA_V1_FEATURES
    if mode == "v1_accel_only_8d":
        return X_v3[:, :8], SCHEMA_V1_FEATURES[:8]
    if mode == "v2_time_16d":
        return X_v3[:, :16], SCHEMA_V2_FEATURES[:16]
    if mode == "v2_freq_14d":
        idx = list(range(10)) + [16, 17, 18, 19]
        return X_v3[:, idx], [SCHEMA_V2_FEATURES[i] for i in idx]
    if mode == "v2_20d":
        return X_v3[:, :20], SCHEMA_V2_FEATURES
    if mode == "v3_orient_only_14d":
        idx = list(range(10)) + [20, 21, 22, 23]
        return X_v3[:, idx], [SCHEMA_V3_FEATURES[i] for i in idx]
    if mode == "v3_24d":
        return X_v3, SCHEMA_V3_FEATURES
    raise ValueError(f"Unknown feature mode: {mode}")
