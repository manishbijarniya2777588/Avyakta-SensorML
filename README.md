# AVYAKTA (अव्यक्त) — Sensor Intelligence Platform & Road Anomaly Detection

Avyakta is a native Android application engineered for motion sensing, high-resolution smartphone telemetry recording, manual observation logging, and on-device unsupervised machine learning clustering and anomaly detection.

---

## 🏛️ Architecture & Engineering Design

The project is built on modern Android enterprise architecture adhering to Google's recommended architecture principles:

- **UI Layer**: Declarative Jetpack Compose + Material 3 Dark Palette with dynamic visual states, high-contrast typography, and Canvas-driven custom telemetry visualizations.
- **State Management & ViewModel**: MVVM with unidirectional data flow (UDF) via Kotlin Coroutines `StateFlow` and reactive UI bindings.
- **Hardware Telemetry Pipeline**:
  - `SensorRecordingService`: Android Foreground Service operating with `WAKE_LOCK` and persistent notification channel to record continuously in the background without lifecycle interruptions.
  - Multi-sensor collection: 3-Axis Accelerometer ($a_x, a_y, a_z$), 3-Axis Gyroscope ($g_x, g_y, g_z$), combined vector magnitude ($|a| = \sqrt{a_x^2 + a_y^2 + a_z^2}$), and GPS (Latitude, Longitude, Altitude, Speed in m/s).
  - Dynamically configurable sampling rates (5 Hz, 10 Hz, 20 Hz, 50 Hz) based on Android hardware availability.
- **Persistence Layer**:
  - Room Object-Relational Mapping (SQLite) storing `SensorReading` observations and `ClusterResult` records.
  - Indexed sessions supporting independent manual inputs (`source = manual`), streaming hardware sensor observations (`source = sensor`), and batch file imports (`source = import`).
- **Unsupervised ML Engine**:
  - `KMeansEngine`: Pure on-device Lloyd's algorithm with K-Means++ probabilistic centroid initialization, multi-restart optimization ($N_{init} = 5$), Z-score feature standardization, silhouette scoring for cluster cohesion/separation assessment, and elbow method for automatic optimal $k$ discovery.
- **Dynamic Dataset Ingestion**:
  - `CsvImporter`: Resilient streaming parser with header normalization, supporting standard road surface and accelerometer datasets including GPS coordinates, velocity, and variable column naming schemes.

---

## 📱 Application Screens & Navigation

1. **Dashboard (`Home`)**:
   - Live telemetry status indicator and pulse recording badge.
   - Global metrics counters: Total observations, active recording sessions, and cluster runs.
   - Data source distribution stacked bar (Hardware Sensors vs. Manual vs. Imported data).
   - Real-time session activity visualizer (Canvas-based bar chart).
   - Quick Action triggers.
2. **Recording (`Record`)**:
   - Animated pulse recording button with haptic-ready states.
   - Real-time gauge for accelerometer magnitude with dynamic color coding (safe / moderate / peak).
   - Real-time sensor chip telemetry for Accelerometer, Gyroscope, and GPS.
   - Runtime location permission verification with non-blocking user guidance.
3. **Manual Entry (`Manual`)**:
   - Comprehensive form for manual entry: $A_x, A_y, A_z$, $G_x, G_y, G_z$, Latitude, Longitude, Speed, Altitude, and Label.
   - Quick one-tap presets: *At Rest*, *Walking*, *Running*, *Vehicle*.
   - Input validation and history of recent manual inputs.
4. **Data Management (`Data`)**:
   - Dual-tab view: Sessions and Individual Observations.
   - Detailed session inspection with count, timestamp, and delete confirmation dialogs.
   - High-performance scrolling list with source and cluster badges.
5. **Machine Learning & Analytics (`ML`)**:
   - Interactive cluster slider ($k = 2 \dots 8$) and cluster color indicators.
   - Auto $k$ detection via elbow analysis.
   - Detailed metrics: Inertia (WCSS), Silhouette Score with linguistic quality rating (*Poor*, *Fair*, *Good*, *Excellent*), cluster population progress bars, and denormalized centroid coordinate breakdowns.
6. **Import & Export (`Import`)**:
   - System file picker integration for CSV files.
   - Ingestion status report with error logging and success counts.
   - Supported schema reference documentation.
   - Safe database management utilities.

---

## 🛠️ Building & Compiling

### Requirements
- **JDK**: OpenJDK 17 or 21
- **Android SDK**: Compile SDK 36, Min SDK 26, Target SDK 36
- **Gradle**: 9.1.0 or Gradle Wrapper

### Command Line Build
To compile the APK from terminal:
```bash
./gradlew assembleDebug
```
Or on Windows:
```cmd
gradlew.bat assembleDebug
```

The generated APK will be output to:
```
app/build/outputs/apk/debug/app-debug.apk
```
