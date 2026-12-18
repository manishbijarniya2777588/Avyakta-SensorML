# AVYAKTA — Verified Build & Testing Report

## 1. Gradle Build & Environment Diagnosis
- **Root Causes Identified**:
  1. System `/usr/lib/jvm/java-21-openjdk-amd64` only contained a JRE (no `javac`), causing `Toolchain installation ... does not provide [JAVA_COMPILER]`. Fixed by installing Linux Temurin JDK 21 (`javac 21.0.13`) at `/home/JAAT-HACKER/jdk21/jdk-21.0.13+9`.
  2. `local.properties` pointed to Windows SDK (`C:\Users\manis\AppData\Local\Android\Sdk`) which only had Windows `.exe` `build-tools`. Configured `/home/JAAT-HACKER/android-sdk` with Linux `build-tools 34.0.0`, `platform-tools 37.0.3`, and symlinked `platforms/android-36`, `licenses`, and `extras`.
  3. `IsolationForest.toJson()` previously used `org.json.JSONObject`, which is stubbed in local JVM unit tests (`android.jar`). Replaced with pure-Kotlin serialization/parsing so ML model persistence runs identically on Android ART and local JVM unit tests.

## 2. Unit Test Results (`./gradlew testDebugUnitTest`)
Executed via Gradle 9.1.0 / AGP 8.7.3 — **5/5 tests passed (0 failures, 0 errors, 0 skipped)**:
- `realBundledDatasetPipelineRunsEndToEnd`: Verified end-to-end parsing of `sample_road_dataset.csv` (>1,900 rows), sliding-window segmentation, 10-feature extraction, Isolation Forest training, LOF scoring, and anomaly flagging.
- `isolationForestIsolatesRoadPotholeSpikesAndPersistsJson`: Verified Isolation Forest isolates injected vertical/lateral impact spikes, computes LOF comparison scores, serializes the trained forest to JSON, reloads it, and reproduces identical scores within `1e-9`.
- `manualEntriesAloneCannotTrainTimeWindowPipeline`: Verified guardrail rejecting isolated manual entries as insufficient for continuous time-window ML training.
- `lofDetectsOutlierPoint`: Verified Local Outlier Factor density scoring isolates spatial feature outliers.
- `kMeansAndUniversalImporterWorkOnCsv`: Verified `UniversalDatasetImporter` schema discovery/ingestion and `KMeansEngine` clustering.

## 3. APK Verification
- **Output APK**: `app/build/outputs/apk/debug/app-debug.apk`
- **APK Signature (`apksigner verify`)**: Verified (`APK Signature Scheme v2: true`, 1 signer).
- **Manifest (`aapt dump badging`)**: `com.avyakta.sensorml`, `minSdk=26`, `targetSdk=36`, offline-first (no `INTERNET` permission).
- **Device/Emulator Installation**: Not verified in this session because `adb devices` reported 0 attached devices/emulators over WSL.
