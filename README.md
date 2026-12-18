# AVYAKTA (अव्यक्त) — Offline Edge-AI Road Anomaly Detection Platform

**Avyakta** (`com.avyakta.sensorml`) is a native offline-first Android application and reproducible edge-AI research framework for road-surface anomaly detection using smartphone motion & location sensors.

---

## Key Capabilities & Architecture

1. **Dual Data Acquisition Architecture**
   - **Mode A — Quick Field Observation & Universal Import** ([ManualEntryScreen.kt](app/src/main/java/com/avyakta/sensorml/ui/screens/ManualEntryScreen.kt), [ImportScreen.kt](app/src/main/java/com/avyakta/sensorml/ui/screens/ImportScreen.kt)):
     - 3-tap field condition reports (`source = "manual"`, strictly excluded from time-window ML training).
     - Universal dynamic ingestion ([UniversalDatasetImporter.kt](app/src/main/java/com/avyakta/sensorml/ml/UniversalDatasetImporter.kt)) supporting `CSV`, `TXT` (comma/tab/semicolon/whitespace + headerless Mendeley `m/s² -> g` traces), `JSON`/`JSONL`, and nested `ZIP` archives (Zip Slip protected, 64 MB cap) with schema discovery, manual column mapping, original file preservation (`filesDir/imports/`), and `1x–25x` live stream replay.
   - **Mode B — Foreground Smartphone Sensor Recording** ([SensorRecordingService.kt](app/src/main/java/com/avyakta/sensorml/sensor/SensorRecordingService.kt), [RecordScreen.kt](app/src/main/java/com/avyakta/sensorml/ui/screens/RecordScreen.kt)):
     - Dynamic runtime hardware detection for `Accelerometer`, `Linear Acceleration`, `Gyroscope`, `Magnetometer`, `Rotation Vector`, and `GPS`/`Fused`/`Network` location.
     - Foreground service with `PARTIAL_WAKE_LOCK`, persistent notification, `START` / `PAUSE` / `RESUME` / `STOP` controls, dual timestamps (wall-clock ms + monotonic `elapsedRealtimeNanos`), measured `achievedRateHz`, raw stream logging (`filesDir/sessions/<id>.csv`), and batched Room SQLite persistence (`avyakta_db` v3).

2. **On-Device Unsupervised ML & Consensus Pipeline**
   - **Versioned Feature Extraction** ([FeatureExtractor.kt](app/src/main/java/com/avyakta/sensorml/ml/FeatureExtractor.kt)):
     - Consistent zero-mean centering on both raw `ACC` and `LACC`, 2.0-second windows (`40` samples @ 20 Hz, 50% overlap):
     - `v1_10d` (default): `RMS`, `Std Dev`, `Variance`, `Peak Accel`, `Peak-to-Peak`, `Signal Energy`, `Skewness`, `Excess Kurtosis`, `Gyro RMS`, `Mean Speed`.
     - `v3_orient_14d`: adds 3D gravity-axis orientation projections (`Vert RMS`, `Horiz RMS`, `Vert Peak`, `Gyro Peak`).
   - **Primary & Density Models** ([IsolationForest.kt](app/src/main/java/com/avyakta/sensorml/ml/IsolationForest.kt), [LocalOutlierFactor.kt](app/src/main/java/com/avyakta/sensorml/ml/LocalOutlierFactor.kt), [RoadAnomalyPipeline.kt](app/src/main/java/com/avyakta/sensorml/ml/RoadAnomalyPipeline.kt)):
     - Pure-Kotlin **Isolation Forest** (`T = 300`, `psi = 256`, schema-versioned JSON serialization).
     - **Bounded-Memory LOF** (`k = 30`, bounded reference buffer `B = 2000`, $O(B)$ memory).
     - **Empirical Quantile Calibration + Weighted Consensus** (`0.80 * cal(IF) + 0.20 * cal(LOF)` + physical one-sided energy gate), plus **Prefix-Frozen Contamination-Resistant Session Adaptation** (trims top 10% adaptation bursts) and **K-Means++** behavioral clustering ([KMeansEngine.kt](app/src/main/java/com/avyakta/sensorml/ml/KMeansEngine.kt)).
   - **Separated Road Quality & Reproducibility Export** ([RoadRatingEngine.kt](app/src/main/java/com/avyakta/sensorml/ml/RoadRatingEngine.kt), [SessionExporter.kt](app/src/main/java/com/avyakta/sensorml/ml/SessionExporter.kt)):
     - Distinguishes statistical anomaly scores from experimental `0–100` Road Quality estimates (explicitly disclaimed as non-IRI calibrated) and exports full JSON experiment logs, CSVs, and ZIP bundles via `FileProvider`.

3. **Python Reproducible Research Suite (`research/`)**
   - [dataset_builder.py](research/dataset_builder.py): Audits all `2,638` Mendeley files, removes 21 duplicate MD5 pairs & corrupted scale traces, standardizes heterogeneous sampling rates (`5–119 Hz` -> `20 Hz`), and creates strict trip-level `train` / `val` / `test` / `test_highrate` partitions.
   - [run_experiments.py](research/run_experiments.py) & [generate_plots.py](research/generate_plots.py): Multi-seed ablations (`5` random seeds), trip-level cluster bootstrap CIs, and publication-quality curves in `research/outputs/plots/`.

---

## Building & Installing

```bash
# Build & run Kotlin unit tests
./gradlew testDebugUnitTest assembleDebug

# Windows PowerShell ADB install
C:\Users\manis\AppData\Local\Android\Sdk\platform-tools\adb.exe install -r app\build\outputs\apk\debug\app-debug.apk
```
