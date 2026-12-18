# AVYAKTA â€” Verified Build, Unit Test & Experiment Report

## 1. Android Build & APK Verification
- **Toolchain:** AGP `8.7.3`, Kotlin `2.0.21`, Gradle `9.1.0`, Temurin JDK `21.0.13`, `compileSdk = 36`, `minSdk = 26`, `targetSdk = 36`.
- **Output APK:** `app/build/outputs/apk/debug/app-debug.apk` (**`18,507,355 bytes`**).
- **Signature Verification (`apksigner verify --verbose`):** Verified (`APK Signature Scheme v2: true`, `1` signer).
- **Manifest Check:** Strictly offline (`NO android.permission.INTERNET`); `SensorRecordingService` uses `foregroundServiceType="location"`; `FileProvider` scopes `exports/`, `sessions/`, and `imports/`.

## 2. Kotlin JVM Unit Test Suite (`testDebugUnitTest`)
Source: `app/src/test/java/com/avyakta/sensorml/RoadAnomalyMlTest.kt`
Result XML: `app/build/test-results/testDebugUnitTest/TEST-com.avyakta.sensorml.RoadAnomalyMlTest.xml`
- **Status:** **9 / 9 Passed** (`0` failures, `0` errors, `0` skipped, runtime `2.399s`):
  1. `isolationForestReproducibilityNormalizationAndSchemaGuard`: Fixed-seed determinism (`1e-12`), training Z-score zero-mean check (`< 1e-9`), JSON round-trip parity (`1e-9`), and `v3_orient_14d` / `v1_10d` schema compatibility check.
  2. `schemaMismatchRejectsIncompatibleVectorAtScoreTime`: Verifies mismatched feature dimensions fail loudly (`IllegalArgumentException`).
  3. `deterministicFeatureExtractionAccAndLaccCenteringParityAndBoundaries`: Verifies window boundary safety (`< 4` samples -> empty), determinism (`1e-12`), and centered `ACC` / `LACC` parity (`stdDev ~ rms`).
  4. `sessionAdaptivePrefixTrainingFreezesAndConsensusOutperformsBoundary`: Verifies `trainAdaptivePrefixAndScoreTail` freezes prefix model before evaluating tail without data leakage.
  5. `realBundledDatasetPipelineRunsEndToEndWithConsensus`: Runs end-to-end on `sample_road_dataset.csv` (`>1,900` rows) using `v3_orient_14d` + `T=300` + `CALIBRATED_WEIGHTED` consensus.
  6. `manualEntriesAloneCannotTrainTimeWindowPipeline`: Rejects manual-only data (`source == "manual"`).
  7. `boundedLofAndEmpiricalCalibratorWorkAtScale`: Verifies `BoundedLOF(k=30, B=500)` over `2,500` points + `EmpiricalScoreCalibrator` bounds `[0, 1]`.
  8. `kMeansAndUniversalImporterCsvJsonPreprocessingWork`: Verifies CSV label parsing and `KMeansEngine`.
  9. `trainAndBenchmarkMendeleyClean20HzDataset`: Fits `IsolationForest(T=300, psi=256, schema=v1_10d)` on `30,085` deduplicated 20 Hz moving Mendeley ACC windows, updates `mendeley_pretrained_iforest.json` (`1,205,335 bytes`), and verifies both Global (`Spec=0.968`) and Session-Adaptive Consensus (`TP=91, FP=8, FN=58, TN=53, Prec=0.919, Rec=0.611, F1=0.734, Spec=0.869`) on the Durgapur tagged benchmark.

## 3. Reproducible Python Research Benchmark (`research/outputs/experiment_results.json`)
Dataset: Mendeley *Smartphone Sensor Data of Indian Cities for Public Bus* (`10.17632/92yrxtv5gn.1`), MD5-deduplicated (`21` duplicate files removed, `308` uncalibrated `ACC` files excluded), standardized to `20 Hz`, strict **trip-level** split (`5` validation trips = `14,195` windows; `8` held-out test trips = `39,076` windows; `5` 119 Hz stress trips = `13,668` windows):

| Method (Post-300s Held-Out Test, 8 Disjoint Trips, 5 Seeds MeanÂ±SD) | ROC-AUC | PR-AUC | Precision | Recall | F1 | Specificity |
|---|---:|---:|---:|---:|---:|---:|
| Phase 1 Baseline (`V1 Global th=0.55`) | `0.6226` | `0.0254` | `0.055` | `0.043` | `0.048` | `0.989` |
| Mode A: Global Pretrained Consensus | `0.6291Â±0.0000` | `0.0255Â±0.0000` | `0.042` | `0.096` | `0.058` | `0.967` |
| Mode B: Session-Adaptive `IF` (`T=300, psi=256`) | `0.7266Â±0.0129` | `0.0311Â±0.0049` | `0.035` | `0.537` | `0.066` | `0.778` |
| Mode B: Session-Adaptive `LOF` (`k=30, B=500`) | **`0.7532Â±0.0000`** | `0.0360Â±0.0000` | **`0.047`** | **`0.633`** | **`0.087`** | `0.807` |
| Mode B: Local `IF+LOF` Consensus (`w=0.80`) | `0.7511Â±0.0049` | **`0.0392Â±0.0046`** | `0.039` | `0.542` | `0.073` | `0.802` |
| Mode C: Hybrid Global + Local Consensus | `0.7156Â±0.0006` | `0.0359Â±0.0001` | `0.044` | `0.197` | `0.072` | **`0.936`** |
| **119 Hz Stress Test (5 trips)** `Mode B Local Cons` | `0.7192` | `0.0357` | â€” | â€” | `0.081` | `0.925` |
| **119 Hz Stress Test (5 trips)** `Mode C Hybrid Cons` | `0.7349` | `0.0416` | â€” | â€” | `0.072` | `0.826` |

- **Per-Category Recall Lift on Held-Out 8-Trip Test Tail (Phase 1 Baseline -> Mode B Local Consensus):**
  - `Pothole`: `1/62 (1.6%)` -> **`42/62 (67.7%)`**
  - `BrokenRoad`: `0/196 (0.0%)` -> **`150/196 (76.5%)`**
  - `Bumper`: `22/281 (7.8%)` -> **`109/281 (38.8%)`**
- **Trip-Level Cluster Bootstrap 95% CI (500 resamples, Mode B Consensus):** `ROC-AUC = 0.747 [0.629, 0.814]`, `PR-AUC = 0.071 [0.016, 0.134]`.

## 4. Explicit Remaining Limitations (Hardware / Field Scope)
- **Physical Android Hardware Benchmarks:** Live phone CPU %, RAM footprint, battery drain %/hr at `10/20/50 Hz`, and `androidTest` Compose UI tests on physical hardware remain unverified in WSL because no Android device was bridged via USB ADB in this session.
- **Physical Pavement Calibration:** `RoadQualityRating` (`0â€“100`, Grades `Aâ€“F`) is an experimental vibration-density heuristic and is **not** calibrated against Class-1 laser profilometer IRI / ISO-8608 measurements.

