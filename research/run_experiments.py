"""
Phases 3-8 Complete Reproducible Research Experimentation Suite.
- Strictly tunes all hyperparameters & thresholds ONLY on val_labeled (5 disjoint trips).
- Freezes winning configurations and evaluates ONCE on held-out test_labeled (8 disjoint trips)
  and test_highrate (5 119Hz trips resampled to 20Hz) across 5 random seeds + trip cluster bootstrap.
"""
import glob
import json
import time
import tracemalloc
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from config import OUTPUT_DIR, SEEDS, WORK_DIR
from features import SCHEMA_V3_FEATURES, extract_windows_from_trip, select_feature_subset
from metrics import compute_roc_pr_auc, evaluate_predictions, select_threshold_on_validation, trip_cluster_bootstrap
from models import BoundedLOFModel, EmpiricalScoreCalibrator, IsolationForestModel


def load_train_windows(kind: str, max_windows: int = 180_000, window_size: int = 40, step_size: int = 20, center_linear: bool = True, seed: int = 42) -> np.ndarray:
    files = sorted(glob.glob(str(WORK_DIR / kind / "*.npy")))
    rng = np.random.default_rng(seed)
    all_x = []
    per_file_cap = max(500, max_windows // max(1, len(files)))
    for f in files:
        arr = np.load(f).astype(np.float64)
        if len(arr) < window_size:
            continue
        n = len(arr)
        X, _, _, _ = extract_windows_from_trip(
            arr, np.zeros((n, 3)), np.zeros(n),
            window_size=window_size, step_size=step_size, fs=20.0, center_linear=center_linear
        )
        if len(X) > per_file_cap:
            X = X[rng.choice(len(X), size=per_file_cap, replace=False)]
        all_x.append(X)
    return np.vstack(all_x)


def load_labeled_split(split: str, window_size: int = 40, step_size: int = 20) -> Dict[str, dict]:
    files = sorted(glob.glob(str(WORK_DIR / split / "*.npz")))
    trips = {}
    for f in files:
        d = np.load(f, allow_pickle=True)
        X, yb, yt, spd = extract_windows_from_trip(
            d["acc_g"], d["gyr_rads"], d["speed_ms"], d["y_bin"], d["y_tag"],
            window_size=window_size, step_size=step_size, fs=20.0, center_linear=True, defect_min_samples=3
        )
        trips[Path(f).stem] = {
            "X": X, "y_bin": yb, "y_tag": yt, "speed": spd, "orig_hz": float(d["orig_hz"][0])
        }
    return trips


def concat_trips(trips: Dict[str, dict], mode: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    Xs, ys, tags, spds = [], [], [], []
    for t in trips.values():
        X_sub, _ = select_feature_subset(t["X"], mode)
        Xs.append(X_sub); ys.append(t["y_bin"]); tags.append(t["y_tag"]); spds.append(t["speed"])
    return np.vstack(Xs), np.concatenate(ys), np.concatenate(tags), np.concatenate(spds)


def apply_energy_gate(scores: np.ndarray, rms_col: np.ndarray, baseline_med_rms: float, factor: float = 0.85) -> np.ndarray:
    """Suppress quiet/parked low-vibration windows below baseline road noise."""
    return np.where(rms_col < factor * baseline_med_rms, scores * 0.1, scores)


def run_adaptive_trip_eval(
    trips: Dict[str, dict],
    feat_mode: str,
    adapt_sec: int,
    eval_start_sec: int,
    n_trees: int,
    subsample: int,
    lof_k: int,
    w_if: float,
    global_if: IsolationForestModel,
    global_lof: BoundedLOFModel,
    cal_global_if: EmpiricalScoreCalibrator,
    cal_global_lof: EmpiricalScoreCalibrator,
    global_keep_idx: List[int],
    energy_gate: bool = True,
    trim_q: float = 0.90,
    seed: int = 42,
) -> Dict[str, dict]:
    """
    Strictly fits adaptation models on unlabeled X[:adapt_sec], freezes them,
    and evaluates on X[eval_start_sec:] for each trip.
    """
    y_by_trip, tag_by_trip = {}, {}
    sc_glob, sc_loc_if, sc_loc_lof, sc_loc_cons, sc_hyb = {}, {}, {}, {}, {}

    for tid, td in trips.items():
        Xw, _ = select_feature_subset(td["X"], feat_mode)
        X_glob_w = td["X"][:, global_keep_idx]
        if len(Xw) <= eval_start_sec + 30:
            continue

        Xp = Xw[:adapt_sec]
        Xe = Xw[eval_start_sec:]
        ye = td["y_bin"][eval_start_sec:]

        # Contamination-resistant adaptation prefix (trim top (1-trim_q) vibration bursts)
        rms_p = Xp[:, 0]
        rms_med = float(np.median(rms_p))
        Xc = Xp[rms_p <= np.quantile(rms_p, trim_q)] if trim_q < 1.0 else Xp
        if len(Xc) < 16:
            Xc = Xp

        loc_if = IsolationForestModel(n_trees, min(subsample, len(Xc)), random_seed=seed).fit(Xc)
        loc_lof = BoundedLOFModel(min(lof_k, max(2, len(Xc) - 2)), max_ref_points=500, random_seed=seed).fit(Xc)

        c_lif = EmpiricalScoreCalibrator().fit(loc_if.score(Xc))
        c_llof = EmpiricalScoreCalibrator().fit(loc_lof.score(Xc))

        p_lif = c_lif.transform(loc_if.score(Xe))
        p_llof = c_llof.transform(loc_lof.score(Xe))
        p_lcons = w_if * p_lif + (1.0 - w_if) * p_llof

        # Global consensus on aligned channels
        Xg_ev = X_glob_w[eval_start_sec:]
        p_gif = cal_global_if.transform(global_if.score(Xg_ev))
        p_glof = cal_global_lof.transform(global_lof.score(Xg_ev))
        p_gcons = 0.7 * p_gif + 0.3 * p_glof

        p_hyb = 0.35 * p_gcons + 0.65 * p_lcons

        if energy_gate:
            rms_e = Xe[:, 0]
            p_lif = apply_energy_gate(p_lif, rms_e, rms_med)
            p_llof = apply_energy_gate(p_llof, rms_e, rms_med)
            p_lcons = apply_energy_gate(p_lcons, rms_e, rms_med)
            p_hyb = apply_energy_gate(p_hyb, rms_e, rms_med)
            p_gcons_g = apply_energy_gate(p_gcons, rms_e, max(rms_med, 0.02))
        else:
            p_gcons_g = p_gcons

        y_by_trip[tid] = ye
        tag_by_trip[tid] = td["y_tag"][eval_start_sec:]
        sc_glob[tid] = p_gcons_g
        sc_loc_if[tid] = p_lif
        sc_loc_lof[tid] = p_llof
        sc_loc_cons[tid] = p_lcons
        sc_hyb[tid] = p_hyb

    return {
        "y_by_trip": y_by_trip,
        "tag_by_trip": tag_by_trip,
        "Global_Consensus": sc_glob,
        "Local_IF": sc_loc_if,
        "Local_LOF": sc_loc_lof,
        "Local_Consensus": sc_loc_cons,
        "Hybrid_Consensus": sc_hyb,
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results = {}

    print("=== Phase 2/3 Verification: Loading 20Hz Resampled Splits (2.0s Window / 1.0s Step) ===")
    X_tr_acc = load_train_windows("train_acc", max_windows=180_000, window_size=40, step_size=20, center_linear=True)
    X_tr_lacc_c = load_train_windows("train_lacc", max_windows=180_000, window_size=40, step_size=20, center_linear=True)
    X_tr_lacc_raw = load_train_windows("train_lacc", max_windows=180_000, window_size=40, step_size=20, center_linear=False)

    val_trips = load_labeled_split("val_labeled", window_size=40, step_size=20)
    test_trips = load_labeled_split("test_labeled", window_size=40, step_size=20)
    highrate_trips = load_labeled_split("test_highrate", window_size=40, step_size=20)

    X_val_all, y_val, tags_val, spd_val = concat_trips(val_trips, "v3_24d")

    # 1. Global Pretrained Reference on ACC (moving baseline >= 0.012g, ACC-compatible channels only)
    _, orient_names = select_feature_subset(X_tr_acc, "v3_orient_only_14d")
    global_keep_idx = [SCHEMA_V3_FEATURES.index(n) for n in orient_names if n not in ("gyro_rms", "mean_speed", "gyro_peak")]
    Xtr_g = X_tr_acc[:, global_keep_idx]
    Xtr_g_moving = Xtr_g[Xtr_g[:, 0] >= 0.012]
    g_if = IsolationForestModel(200, 256, random_seed=42).fit(Xtr_g_moving)
    g_lof = BoundedLOFModel(10, max_ref_points=2000, random_seed=42).fit(Xtr_g_moving)
    rng_cal = np.random.default_rng(42)
    g_cal_sample = Xtr_g_moving[rng_cal.choice(len(Xtr_g_moving), size=min(10_000, len(Xtr_g_moving)), replace=False)]
    cal_g_if = EmpiricalScoreCalibrator().fit(g_if.score(g_cal_sample))
    cal_g_lof = EmpiricalScoreCalibrator().fit(g_lof.score(g_cal_sample))

    # EXP 1: ACC vs LACC algebraic compatibility
    print("\n--- EXP 1: ACC vs LACC Centering & Train Base (Val) ---")
    exp1 = {}
    for k, src in [
        ("acc_only_centered", X_tr_acc),
        ("lacc_uncentered_old", X_tr_lacc_raw),
        ("lacc_centered_fixed", X_tr_lacc_c),
        ("acc_plus_lacc_centered", np.vstack([X_tr_acc[:60000], X_tr_lacc_c[:60000]])),
    ]:
        rocs, prs = [], []
        for s in SEEDS:
            sc = IsolationForestModel(100, 256, random_seed=s).fit(src[:, :8]).score(X_val_all[:, :8])
            roc, pr, *_ = compute_roc_pr_auc(y_val, sc)
            rocs.append(roc); prs.append(pr)
        exp1[k] = {"roc_mean": float(np.mean(rocs)), "roc_std": float(np.std(rocs)), "pr_mean": float(np.mean(prs)), "pr_std": float(np.std(prs))}
        print(f"  {k:24s}: ROC={np.mean(rocs):.4f}±{np.std(rocs):.4f} PR={np.mean(prs):.4f}±{np.std(prs):.4f}")
    results["exp1_acc_lacc_parity"] = exp1

    # EXP 2: Phase 3 Feature Schema Ablation (Session-Adaptive Local IF+LOF with Energy Gate across 5 seeds on Val)
    print("\n--- EXP 2: Feature Schema Ablation (5 Seeds, 180s Adapt on Val Tail) ---")
    exp2 = {}
    for fm in ["v1_accel_only_8d", "v1_10d", "v2_time_16d", "v2_freq_14d", "v2_20d", "v3_orient_only_14d", "v3_24d"]:
        rocs, prs, f1s, lats = [], [], [], []
        for s in SEEDS:
            t0 = time.perf_counter()
            out = run_adaptive_trip_eval(
                val_trips, fm, adapt_sec=180, eval_start_sec=180,
                n_trees=100, subsample=128, lof_k=10, w_if=0.6,
                global_if=g_if, global_lof=g_lof, cal_global_if=cal_g_if, cal_global_lof=cal_g_lof,
                global_keep_idx=global_keep_idx, energy_gate=True, trim_q=0.90, seed=s
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            yt = np.concatenate(list(out["y_by_trip"].values()))
            ys = np.concatenate(list(out["Local_Consensus"].values()))
            _, met = select_threshold_on_validation(yt, ys, 0.90)
            rocs.append(met["roc_auc"]); prs.append(met["pr_auc"]); f1s.append(met["f1"])
            lats.append(dt_ms / max(1, len(yt)))
        _, names = select_feature_subset(X_val_all, fm)
        exp2[fm] = {
            "dims": len(names), "features": names,
            "roc_mean": float(np.mean(rocs)), "roc_std": float(np.std(rocs)),
            "pr_mean": float(np.mean(prs)), "pr_std": float(np.std(prs)),
            "f1_mean": float(np.mean(f1s)), "f1_std": float(np.std(f1s)),
            "ms_per_win": float(np.mean(lats)),
        }
        print(f"  {fm:20s} ({len(names):2d}D): ROC={np.mean(rocs):.4f}±{np.std(rocs):.4f} PR={np.mean(prs):.4f}±{np.std(prs):.4f} F1={np.mean(f1s):.4f}±{np.std(f1s):.4f}")
    results["exp2_feature_ablation"] = exp2
    # Select best feature schema maximizing balanced ROC + PR on Val
    best_feat_mode = max(exp2, key=lambda k: exp2[k]["roc_mean"] + 2.0 * exp2[k]["pr_mean"])
    print(f"  -> Selected Feature Schema on Val: {best_feat_mode}")

    # EXP 3: Phase 4 Isolation Forest Hyperparameter Grid on Val (All 7 Requested Configs)
    print("\n--- EXP 3: Isolation Forest Hyperparameter Grid (5 Seeds on Val) ---")
    if_configs = [(100, 128), (100, 256), (100, 512), (200, 256), (200, 512), (300, 256), (300, 512)]
    exp3 = {}
    for nt, psi in if_configs:
        rocs, prs, f1s, lats, seed_scores = [], [], [], [], []
        for s in SEEDS:
            t0 = time.perf_counter()
            out = run_adaptive_trip_eval(
                val_trips, best_feat_mode, adapt_sec=300, eval_start_sec=300,
                n_trees=nt, subsample=psi, lof_k=10, w_if=1.0,
                global_if=g_if, global_lof=g_lof, cal_global_if=cal_g_if, cal_global_lof=cal_g_lof,
                global_keep_idx=global_keep_idx, energy_gate=True, trim_q=0.90, seed=s
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            yt = np.concatenate(list(out["y_by_trip"].values()))
            ys = np.concatenate(list(out["Local_IF"].values()))
            seed_scores.append(ys)
            _, met = select_threshold_on_validation(yt, ys, 0.90)
            rocs.append(met["roc_auc"]); prs.append(met["pr_auc"]); f1s.append(met["f1"])
            lats.append(dt_ms / max(1, len(yt)))
        seed_std = float(np.mean(np.std(np.vstack(seed_scores), axis=0)))
        key = f"T{nt}_psi{psi}"
        exp3[key] = {
            "n_trees": nt, "subsample": psi,
            "roc_mean": float(np.mean(rocs)), "roc_std": float(np.std(rocs)),
            "pr_mean": float(np.mean(prs)), "pr_std": float(np.std(prs)),
            "f1_mean": float(np.mean(f1s)), "seed_score_std": seed_std, "ms_per_win": float(np.mean(lats)),
        }
        print(f"  {key:12s}: ROC={np.mean(rocs):.4f}±{np.std(rocs):.4f} PR={np.mean(prs):.4f}±{np.std(prs):.4f} F1={np.mean(f1s):.4f} seedStd={seed_std:.4f}")
    results["exp3_iforest_grid"] = exp3
    best_if_key = max(exp3, key=lambda k: exp3[k]["pr_mean"] + 0.5 * exp3[k]["roc_mean"] - 0.1 * exp3[k]["seed_score_std"])
    best_nt, best_psi = exp3[best_if_key]["n_trees"], exp3[best_if_key]["subsample"]
    print(f"  -> Selected IF Hyperparameters: T={best_nt}, psi={best_psi}")

    # EXP 4: Phase 5 Bounded LOF Sweep (k = 5, 10, 15, 20, 30 on Val)
    print("\n--- EXP 4: Bounded LOF k-Sweep (Validation) ---")
    exp4 = {}
    for k in [5, 10, 15, 20, 30]:
        tracemalloc.start()
        t0 = time.perf_counter()
        out = run_adaptive_trip_eval(
            val_trips, best_feat_mode, adapt_sec=300, eval_start_sec=300,
            n_trees=best_nt, subsample=best_psi, lof_k=k, w_if=0.0,
            global_if=g_if, global_lof=g_lof, cal_global_if=cal_g_if, cal_global_lof=cal_g_lof,
            global_keep_idx=global_keep_idx, energy_gate=True, trim_q=0.90, seed=42
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        yt = np.concatenate(list(out["y_by_trip"].values()))
        ys = np.concatenate(list(out["Local_LOF"].values()))
        _, met = select_threshold_on_validation(yt, ys, 0.90)
        met["ms_per_win"] = dt_ms / max(1, len(yt))
        met["peak_mem_kb"] = peak / 1024.0
        exp4[f"k={k}"] = met
        print(f"  LOF k={k:2d}: ROC={met['roc_auc']:.4f} PR={met['pr_auc']:.4f} F1={met['f1']:.4f} mem={peak/1024:.0f}KB")
    results["exp4_lof_sweep"] = exp4
    best_k_key = max(exp4, key=lambda kk: exp4[kk]["pr_auc"] + 0.5 * exp4[kk]["roc_auc"])
    best_k = int(best_k_key.split("=")[1])
    print(f"  -> Selected LOF k={best_k}")

    # EXP 5: Phase 6 IF + LOF Consensus Ablation (Validation)
    print("\n--- EXP 5: IF vs LOF vs AND vs OR vs Calibrated Consensus (Val) ---")
    out_c = run_adaptive_trip_eval(
        val_trips, best_feat_mode, adapt_sec=300, eval_start_sec=300,
        n_trees=best_nt, subsample=best_psi, lof_k=best_k, w_if=0.5,
        global_if=g_if, global_lof=g_lof, cal_global_if=cal_g_if, cal_global_lof=cal_g_lof,
        global_keep_idx=global_keep_idx, energy_gate=True, trim_q=0.90, seed=42
    )
    yt_c = np.concatenate(list(out_c["y_by_trip"].values()))
    p_if_c = np.concatenate(list(out_c["Local_IF"].values()))
    p_lof_c = np.concatenate(list(out_c["Local_LOF"].values()))
    exp5 = {}
    _, exp5["IF_alone"] = select_threshold_on_validation(yt_c, p_if_c, 0.90)
    _, exp5["LOF_alone"] = select_threshold_on_validation(yt_c, p_lof_c, 0.90)
    _, exp5["IF_AND_LOF"] = select_threshold_on_validation(yt_c, np.minimum(p_if_c, p_lof_c), 0.90)
    _, exp5["IF_OR_LOF"] = select_threshold_on_validation(yt_c, np.maximum(p_if_c, p_lof_c), 0.90)
    best_w, best_w_score = 0.6, -1.0
    for w in [0.2, 0.4, 0.5, 0.6, 0.7, 0.8]:
        fused = w * p_if_c + (1.0 - w) * p_lof_c
        _, mw = select_threshold_on_validation(yt_c, fused, 0.90)
        exp5[f"Calibrated_Fusion_w{w}"] = mw
        if mw["pr_auc"] > best_w_score:
            best_w_score = mw["pr_auc"]; best_w = w
    for name, m in exp5.items():
        print(f"  {name:24s}: ROC={m['roc_auc']:.4f} PR={m['pr_auc']:.4f} Prec={m['precision']:.3f} Rec={m['recall']:.3f} F1={m['f1']:.3f} Spec={m['specificity']:.3f}")
    results["exp5_consensus"] = exp5
    print(f"  -> Selected Consensus Weight w_IF={best_w}")

    # EXP 6: Phase 7 Adaptation Durations (30s, 60s, 120s, 300s on Val Tail >= 300s)
    print("\n--- EXP 6: Session Adaptation Duration & Contamination Trimming (Val Tail >=300s) ---")
    exp6 = {}
    for dur_s in [30, 60, 120, 300]:
        out_raw = run_adaptive_trip_eval(
            val_trips, best_feat_mode, adapt_sec=dur_s, eval_start_sec=300,
            n_trees=best_nt, subsample=best_psi, lof_k=best_k, w_if=best_w,
            global_if=g_if, global_lof=g_lof, cal_global_if=cal_g_if, cal_global_lof=cal_g_lof,
            global_keep_idx=global_keep_idx, energy_gate=True, trim_q=1.0, seed=42
        )
        out_trim = run_adaptive_trip_eval(
            val_trips, best_feat_mode, adapt_sec=dur_s, eval_start_sec=300,
            n_trees=best_nt, subsample=best_psi, lof_k=best_k, w_if=best_w,
            global_if=g_if, global_lof=g_lof, cal_global_if=cal_g_if, cal_global_lof=cal_g_lof,
            global_keep_idx=global_keep_idx, energy_gate=True, trim_q=0.90, seed=42
        )
        yt_d = np.concatenate(list(out_trim["y_by_trip"].values()))
        _, m_a = select_threshold_on_validation(yt_d, np.concatenate(list(out_trim["Global_Consensus"].values())), 0.90)
        _, m_b_raw = select_threshold_on_validation(yt_d, np.concatenate(list(out_raw["Local_Consensus"].values())), 0.90)
        _, m_b_trm = select_threshold_on_validation(yt_d, np.concatenate(list(out_trim["Local_Consensus"].values())), 0.90)
        _, m_c = select_threshold_on_validation(yt_d, np.concatenate(list(out_trim["Hybrid_Consensus"].values())), 0.90)
        exp6[f"dur_{dur_s}s"] = {"ModeA_Global": m_a, "ModeB_Untrimmed": m_b_raw, "ModeB_Trimmed90": m_b_trm, "ModeC_Hybrid": m_c}
        print(f"  {dur_s:3d}s -> ModeA ROC={m_a['roc_auc']:.4f} PR={m_a['pr_auc']:.4f} | ModeB_Raw ROC={m_b_raw['roc_auc']:.4f} PR={m_b_raw['pr_auc']:.4f} | ModeB_Trim ROC={m_b_trm['roc_auc']:.4f} PR={m_b_trm['pr_auc']:.4f} F1={m_b_trm['f1']:.3f} | ModeC ROC={m_c['roc_auc']:.4f} PR={m_c['pr_auc']:.4f} F1={m_c['f1']:.3f}")
    results["exp6_adaptation_durations"] = exp6

    # Freeze best thresholds on Validation
    th_val_glob, _ = select_threshold_on_validation(yt_d, np.concatenate(list(out_trim["Global_Consensus"].values())), 0.90)
    th_val_loc, _ = select_threshold_on_validation(yt_d, np.concatenate(list(out_trim["Local_Consensus"].values())), 0.90)
    th_val_hyb, _ = select_threshold_on_validation(yt_d, np.concatenate(list(out_trim["Hybrid_Consensus"].values())), 0.90)

    # EXP 7: Phase 8 Speed Regimes on Validation
    print("\n--- EXP 7: Speed-Stratified & Orientation Robustness (Validation) ---")
    exp7 = {}
    out_v_spd = run_adaptive_trip_eval(
        val_trips, best_feat_mode, adapt_sec=300, eval_start_sec=300,
        n_trees=best_nt, subsample=best_psi, lof_k=best_k, w_if=best_w,
        global_if=g_if, global_lof=g_lof, cal_global_if=cal_g_if, cal_global_lof=cal_g_lof,
        global_keep_idx=global_keep_idx, energy_gate=True, trim_q=0.90, seed=42
    )
    spd_tail_v = np.concatenate([td["speed"][300:] for tid, td in val_trips.items() if tid in out_v_spd["y_by_trip"]])
    sc_tail_v = np.concatenate(list(out_v_spd["Local_Consensus"].values()))
    yt_tail_v = np.concatenate(list(out_v_spd["y_by_trip"].values()))
    for rname, mask in [
        ("LowSpeed(<4 m/s)", spd_tail_v < 4.0),
        ("MidSpeed(4-8 m/s)", (spd_tail_v >= 4.0) & (spd_tail_v < 8.0)),
        ("HighSpeed(>=8 m/s)", spd_tail_v >= 8.0),
    ]:
        if np.sum(yt_tail_v[mask] == 1) >= 5:
            m_sp = evaluate_predictions(yt_tail_v[mask], sc_tail_v[mask], th_val_loc)
            exp7[rname] = m_sp
            print(f"  {rname:18s} (n={np.sum(mask):4d}, pos={np.sum(yt_tail_v[mask]):3d}): ROC={m_sp['roc_auc']:.4f} PR={m_sp['pr_auc']:.4f} F1={m_sp['f1']:.3f} Spec={m_sp['specificity']:.3f}")
    results["exp7_speed_regimes"] = exp7

    # -------------------------------------------------------------------------
    # EXP 8: FINAL FROZEN HELD-OUT EVALUATION (8 TEST TRIPS + 5 HIGH-RATE 119Hz)
    # -------------------------------------------------------------------------
    print("\n=== FINAL FROZEN HELD-OUT TEST EVALUATION (8 Disjoint Test Trips, Post-300s Tail) ===")
    m_base = IsolationForestModel(100, 256, random_seed=42).fit(np.vstack([X_tr_acc[:60000, :10], X_tr_lacc_raw[:60000, :10]]))

    # Run 5 seeds for statistical stability on held-out test set
    te_metrics_by_mode = {"ModeA_Global_Consensus": [], "ModeB_Local_IF": [], "ModeB_Local_LOF": [], "ModeB_Local_Consensus": [], "ModeC_Hybrid_Consensus": []}
    for s in SEEDS:
        out_te = run_adaptive_trip_eval(
            test_trips, best_feat_mode, adapt_sec=300, eval_start_sec=300,
            n_trees=best_nt, subsample=best_psi, lof_k=best_k, w_if=best_w,
            global_if=g_if, global_lof=g_lof, cal_global_if=cal_g_if, cal_global_lof=cal_g_lof,
            global_keep_idx=global_keep_idx, energy_gate=True, trim_q=0.90, seed=s
        )
        yt_te = np.concatenate(list(out_te["y_by_trip"].values()))
        te_metrics_by_mode["ModeA_Global_Consensus"].append(evaluate_predictions(yt_te, np.concatenate(list(out_te["Global_Consensus"].values())), th_val_glob))
        te_metrics_by_mode["ModeB_Local_IF"].append(evaluate_predictions(yt_te, np.concatenate(list(out_te["Local_IF"].values())), th_val_loc))
        te_metrics_by_mode["ModeB_Local_LOF"].append(evaluate_predictions(yt_te, np.concatenate(list(out_te["Local_LOF"].values())), th_val_loc))
        te_metrics_by_mode["ModeB_Local_Consensus"].append(evaluate_predictions(yt_te, np.concatenate(list(out_te["Local_Consensus"].values())), th_val_loc))
        te_metrics_by_mode["ModeC_Hybrid_Consensus"].append(evaluate_predictions(yt_te, np.concatenate(list(out_te["Hybrid_Consensus"].values())), th_val_hyb))

    # Baseline on exact same held-out test tail
    sc_base_tail = np.concatenate([m_base.score(td["X"][300:, :10]) for tid, td in test_trips.items() if tid in out_te["y_by_trip"]])
    met_base_te = evaluate_predictions(yt_te, sc_base_tail, 0.55)

    # Bootstrap 95% CIs across the 8 held-out trips (seed=42)
    out_te_s42 = run_adaptive_trip_eval(
        test_trips, best_feat_mode, adapt_sec=300, eval_start_sec=300,
        n_trees=best_nt, subsample=best_psi, lof_k=best_k, w_if=best_w,
        global_if=g_if, global_lof=g_lof, cal_global_if=cal_g_if, cal_global_lof=cal_g_lof,
        global_keep_idx=global_keep_idx, energy_gate=True, trim_q=0.90, seed=42
    )
    tids_te = list(out_te_s42["y_by_trip"].keys())
    boot_local = trip_cluster_bootstrap(tids_te, out_te_s42["y_by_trip"], out_te_s42["Local_Consensus"], th_val_loc, n_boot=500)
    boot_hyb = trip_cluster_bootstrap(tids_te, out_te_s42["y_by_trip"], out_te_s42["Hybrid_Consensus"], th_val_hyb, n_boot=500)

    # Per-tag breakdown
    tags_te_cat = np.concatenate(list(out_te_s42["tag_by_trip"].values()))
    sc_loc_s42 = np.concatenate(list(out_te_s42["Local_Consensus"].values()))
    sc_hyb_s42 = np.concatenate(list(out_te_s42["Hybrid_Consensus"].values()))
    tag_breakdown = {}
    for tg in ["Pothole", "Bumper", "BrokenRoad", "Turn", "BusStop", "Normal"]:
        m = tags_te_cat == tg
        if np.sum(m) > 0:
            tag_breakdown[tg] = {
                "total": int(np.sum(m)),
                "baseline_flagged": int(np.sum(sc_base_tail[m] >= 0.55)),
                "local_cons_flagged": int(np.sum(sc_loc_s42[m] >= th_val_loc)),
                "hybrid_cons_flagged": int(np.sum(sc_hyb_s42[m] >= th_val_hyb)),
            }

    # High-rate 119 Hz held-out evaluation (mode B + mode C)
    out_hr = run_adaptive_trip_eval(
        highrate_trips, best_feat_mode, adapt_sec=300, eval_start_sec=300,
        n_trees=best_nt, subsample=best_psi, lof_k=best_k, w_if=best_w,
        global_if=g_if, global_lof=g_lof, cal_global_if=cal_g_if, cal_global_lof=cal_g_lof,
        global_keep_idx=global_keep_idx, energy_gate=True, trim_q=0.90, seed=42
    )
    yt_hr = np.concatenate(list(out_hr["y_by_trip"].values()))
    met_hr_loc = evaluate_predictions(yt_hr, np.concatenate(list(out_hr["Local_Consensus"].values())), th_val_loc)
    met_hr_hyb = evaluate_predictions(yt_hr, np.concatenate(list(out_hr["Hybrid_Consensus"].values())), th_val_hyb)

    agg = {}
    for mname, mlist in te_metrics_by_mode.items():
        agg[mname] = {
            k: [float(np.mean([x[k] for x in mlist])), float(np.std([x[k] for x in mlist]))]
            for k in ["roc_auc", "pr_auc", "precision", "recall", "f1", "specificity"]
        }
        print(f"  {mname:24s}: ROC={agg[mname]['roc_auc'][0]:.4f}±{agg[mname]['roc_auc'][1]:.4f} PR={agg[mname]['pr_auc'][0]:.4f}±{agg[mname]['pr_auc'][1]:.4f} Prec={agg[mname]['precision'][0]:.3f} Rec={agg[mname]['recall'][0]:.3f} F1={agg[mname]['f1'][0]:.3f} Spec={agg[mname]['specificity'][0]:.3f}")
    print(f"  {'Phase1_Baseline_V1_th0.55':24s}: ROC={met_base_te['roc_auc']:.4f} PR={met_base_te['pr_auc']:.4f} Prec={met_base_te['precision']:.3f} Rec={met_base_te['recall']:.3f} F1={met_base_te['f1']:.3f} Spec={met_base_te['specificity']:.3f}")
    print(f"  HighRate 119Hz LocalCons  : ROC={met_hr_loc['roc_auc']:.4f} PR={met_hr_loc['pr_auc']:.4f} F1={met_hr_loc['f1']:.3f} Spec={met_hr_loc['specificity']:.3f}")
    print(f"  HighRate 119Hz HybridCons : ROC={met_hr_hyb['roc_auc']:.4f} PR={met_hr_hyb['pr_auc']:.4f} F1={met_hr_hyb['f1']:.3f} Spec={met_hr_hyb['specificity']:.3f}")
    print("  Per-Tag Breakdown:", tag_breakdown)
    print("  Trip Bootstrap 95% CI (Local_Consensus):", boot_local)

    results["exp8_frozen_test"] = {
        "selected_config": {
            "feature_mode": best_feat_mode,
            "n_trees": best_nt, "subsample": best_psi, "lof_k": best_k,
            "w_if": best_w, "adapt_sec": 300, "trim_q": 0.90, "energy_gate": True,
            "val_thresholds": {"global": th_val_glob, "local": th_val_loc, "hybrid": th_val_hyb},
        },
        "baseline_v1_test": met_base_te,
        "test_5seed_mean_std": agg,
        "trip_bootstrap_95ci_local": boot_local,
        "trip_bootstrap_95ci_hybrid": boot_hyb,
        "per_tag_breakdown": tag_breakdown,
        "highrate_119hz_test": {"local_consensus": met_hr_loc, "hybrid_consensus": met_hr_hyb},
        "seed42_arrays_for_plots": {
            "y_test": yt_te.tolist(),
            "sc_base": sc_base_tail.tolist(),
            "sc_glob": np.concatenate(list(out_te_s42["Global_Consensus"].values())).tolist(),
            "sc_loc_if": np.concatenate(list(out_te_s42["Local_IF"].values())).tolist(),
            "sc_loc_lof": np.concatenate(list(out_te_s42["Local_LOF"].values())).tolist(),
            "sc_loc_cons": sc_loc_s42.tolist(),
            "sc_hyb": sc_hyb_s42.tolist(),
        },
    }

    with open(OUTPUT_DIR / "experiment_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved complete results JSON:", OUTPUT_DIR / "experiment_results.json")


if __name__ == "__main__":
    main()
