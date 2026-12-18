# AVYAKTA — Research Methodology, Ablation Results & Reproducibility Guide

## 1. Problem Statement & Hypotheses
Smartphone crowdsourcing offers low-cost road-surface health monitoring, yet cross-vehicle deployment fails when unsupervised anomaly detectors trained on noisy multi-city bus fleets encounter smoother vehicles, tilted phone mounts, or different sensor sampling rates (`5 Hz` vs `119 Hz`).

**Hypotheses Tested:**
- **H1 (Data & Schema Hygiene):** Eliminating MD5-duplicate recordings, corrupted gravity scales (`!= 1g`), algebraic `ACC`/`LACC` centering mismatches, and heterogeneous sampling-rate shifts stabilizes baseline distributions.
- **H2 (Session Adaptation & Physical Energy Gating):** Unsupervised Isolation Forest trained cross-city exhibits poor zero-shot transfer due to fleet vibration shift; adapting strictly on an unlabeled, contamination-trimmed initial trip prefix (`120s–300s`) combined with a one-sided physical energy gate suppresses parked/smooth false alarms and significantly increases road-defect recall and ROC/PR-AUC.
- **H3 (Calibrated IF + LOF Consensus):** Combining ECDF-quantile-calibrated Isolation Forest and Bounded Local Outlier Factor ($k=30$) outperforms either standalone detector in PR-AUC on unseen multi-trip road data.

---

## 2. Dataset Audit & Reproducible Manifest (`research/dataset_builder.py`)
- **Archive:** Mendeley Data `10.17632/92yrxtv5gn.1` (`2,638` files, `486 MB` compressed / `2,819.44 MB` uncompressed across `Kolkata`, `Bhubaneswar`, `Durgapur`).
- **Audit Results (`research/outputs/dataset_manifest.csv`):**
  - **Included:** `274` verified unique motion files.
  - **Excluded (`2,364`):** `1,995` auxiliary non-motion logs (`Wi-Fi`, `Decibels`, `Frequency`, `DeviceInfo`, `GPS`), `308` uncalibrated `ACC` logs (resting median outside `0.75g–1.30g`), `29` files `<40` samples, `21` exact MD5 duplicate trip files, `6` tiny/non-txt files, `4` reserved sister Durgapur trips, `1` uncalibrated `LACC`.
- **Leakage-Safe Splits (20 Hz standardized, `40`-sample = `2.0s` windows, `20`-sample = `1.0s` step):**
  - `train_acc` (`31` streams, `1,834,531` 20 Hz samples) & `train_lacc` (`207` streams, `8,676,941` 20 Hz samples) — strictly unlabeled `Kolkata` + `Bhubaneswar` + untagged `Durgapur`.
  - `val_labeled` (`5` tagged `Durgapur` trips, `14,195` windows, `362` road-defect windows) — sole split used for all tuning & threshold selection (`min_specificity = 0.90`).
  - `test_labeled` (`8` disjoint held-out `Durgapur` trips, `39,076` windows, `565` defect windows: `Pothole`, `Bumper`, `BrokenRoad`) — touched ONCE after configuration freeze.
  - `test_highrate` (`5` held-out `119 Hz` `Durgapur` trips resampled to `20 Hz`, `13,668` windows, `190` defect windows).

---

## 3. Feature Engineering & Ablation (`val_labeled`, 5 Random Seeds)
Schemas evaluated on identical 2.0s windows (`mean ± std` across seeds `42, 101, 202, 303, 404` under `180s` session adaptation):

| Schema ID | Dims | Features | Val ROC-AUC | Val PR-AUC | Val F1 |
|---|---:|---|---:|---:|---:|
| `v1_accel_only_8d` | 8 | Dynamic accel time stats | `0.7071±0.0017` | `0.1514±0.0018` | `0.1654±0.0037` |
| `v1_10d` *(Selected PR)* | 10 | `v1_8d` + `gyro_rms`, `mean_speed` | `0.7357±0.0029` | **`0.1646±0.0091`** | `0.1645±0.0051` |
| `v2_time_16d` | 16 | `v1_10d` + ZCR, Crest, MAD, MedAD, Entropy, Jerk | `0.7228±0.0021` | `0.1543±0.0058` | `0.1593±0.0039` |
| `v2_freq_14d` | 14 | `v1_10d` + FFT DomFreq, Centroid, SpecEnt, HighBand | `0.7262±0.0021` | `0.1327±0.0197` | **`0.1818±0.0298`** |
| `v2_20d` | 20 | Combined Time + FFT | `0.7216±0.0014` | `0.1425±0.0199` | `0.1725±0.0124` |
| `v3_orient_only_14d` *(Top ROC)* | 14 | `v1_10d` + 3D Gravity-Proj (`vert_rms`, `horiz_rms`, `vert_peak`, `gyro_peak`) | **`0.7410±0.0007`** | `0.1543±0.0025` | `0.1800±0.0040` |
| `v3_24d` | 24 | Full Time + FFT + 3D Orientation | `0.7285±0.0020` | `0.1523±0.0324` | `0.1807±0.0106` |

*Finding:* Blindly stacking FFT/ZCR/Entropy (`v2_20d`) lowered PR-AUC (`0.1425`) relative to `v1_10d` (`0.1646`). Both `v1_10d` (highest PR-AUC) and `v3_orient_14d` (highest ROC-AUC `0.7410` and lowest seed variance `±0.0007`) are preserved as versioned schemas in Kotlin (`FeatureSchema`).

---

## 4. Hyperparameter Grids, Consensus & Session Adaptation (`val_labeled`)
- **Isolation Forest Grid (`T`, `psi`):** Variance decreased monotonically as trees increased (`seedStd` dropped from `0.0255` at `T=100, psi=128` to **`0.0146`** at `T=300, psi=256`, achieving top `F1 = 0.1739` and `ROC = 0.7346`). Selected **`T = 300, psi = 256`**.
- **Bounded LOF Sweep (`B = 500` local / `2000` global):** Sweeping $k \in \{5, 10, 15, 20, 30\}$ improved ROC-AUC monotonically (`0.7272 -> 0.7402`), selecting **`k = 30`**.
- **Consensus Comparison (`val_labeled`):**
  - `IF alone`: `ROC=0.7366, PR=0.1473, F1=0.171`
  - `LOF alone`: `ROC=0.7402, PR=0.1698, F1=0.142`
  - `IF AND LOF`: `ROC=0.7395, PR=0.1652, F1=0.170`
  - `IF OR LOF`: `ROC=0.7386, PR=0.1560, F1=0.150`
  - `Calibrated Weighted (w=0.80)`: `ROC=0.7376, PR=0.1666`, **highest `F1 = 0.173`** (`Prec=0.126, Spec=0.951`).
- **Adaptation Duration & Contamination Trimming (Post-300s Val Tail):**
  - `30s` -> `ROC=0.5327`, `60s` -> `0.6299`, `120s` -> `0.6443` (`PR=0.1430`), `300s Trimmed90` -> **`ROC=0.7376, PR=0.1666, F1=0.173`** (vs `ModeA Global ROC=0.5494, PR=0.0275` and untrimmed `300s PR=0.0900`). Trimming top 10% vibration bursts from the adaptation window nearly doubled validation PR-AUC (`0.0900 -> 0.1666`).
- **Speed Stratification (`val_labeled`):** Performance is strongest at urban defect speeds (`<4 m/s: ROC=0.7859, PR=0.2454`; `4–8 m/s: ROC=0.7169, PR=0.1884`; `>=8 m/s: ROC=0.6836, PR=0.0714`), confirming the need for speed-aware interpretation.

---

## 5. Publication Figures Generated
Located in `research/outputs/plots/`:
1. `fig1_roc_pr_curves.png` — Held-out Test ROC & PR curves (6 detectors).
2. `fig2_feature_and_if_ablation.png` — Feature schema ablation + Isolation Forest `(T, psi)` sensitivity.
3. `fig3_adaptation_and_speed.png` — Adaptation duration curve (`30s–300s`) + Speed-stratified performance.
4. `fig4_tag_breakdown_and_scores.png` — Per-category (`Pothole`, `Bumper`, `BrokenRoad`, `Turn`, `BusStop`, `Normal`) rates & score distributions.

---

## 6. Reproducibility Commands
```bash
# 1. Build manifest & leakage-safe 20Hz trip splits
python3 research/dataset_builder.py

# 2. Run all Phases 3-8 experiments (Val tuning -> frozen 8-trip Test + 5-seed + Bootstrap)
python3 research/run_experiments.py

# 3. Generate figures
python3 research/generate_plots.py

# 4. Run 9 Kotlin parity & Mendeley unit tests + build signed APK
./gradlew testDebugUnitTest assembleDebug
```

## 7. Key References
1. Liu, F. T., Ting, K. M., & Zhou, Z.-H. (2008). *Isolation Forest*. IEEE ICDM, 413–422.
2. Breunig, M. M., Kriegel, H.-P., Ng, R. T., & Sander, J. (2000). *LOF: Identifying Density-Based Local Outliers*. ACM SIGMOD, 93–104.
3. *Smartphone Sensor Data of Indian Cities for Public Bus*, Mendeley Data v1, DOI: `10.17632/92yrxtv5gn.1`.
