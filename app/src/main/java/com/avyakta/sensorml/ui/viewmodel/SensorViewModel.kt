package com.avyakta.sensorml.ui.viewmodel

import android.app.Application
import android.content.Intent
import android.net.Uri
import android.os.Build
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.avyakta.sensorml.data.db.AppDatabase
import com.avyakta.sensorml.data.model.AnomalyEvent
import com.avyakta.sensorml.data.model.ClusterResult
import com.avyakta.sensorml.data.model.RecordingSession
import com.avyakta.sensorml.data.model.SensorReading
import com.avyakta.sensorml.data.model.TrainedModelMetadata
import com.avyakta.sensorml.data.repository.SensorRepository
import com.avyakta.sensorml.ml.ConsensusMode
import com.avyakta.sensorml.ml.DiscoveredSchema
import com.avyakta.sensorml.ml.FeatureExtractor
import com.avyakta.sensorml.ml.FeatureSchema
import com.avyakta.sensorml.ml.IsolationForest
import com.avyakta.sensorml.ml.KMeansEngine
import com.avyakta.sensorml.ml.ModelBenchmarkRating
import com.avyakta.sensorml.ml.RoadAnomalyPipeline
import com.avyakta.sensorml.ml.RoadQualityRating
import com.avyakta.sensorml.ml.RoadRatingEngine
import com.avyakta.sensorml.ml.SessionExporter
import com.avyakta.sensorml.ml.UniversalDatasetImporter
import com.avyakta.sensorml.ml.WindowFeatures
import com.avyakta.sensorml.sensor.HardwareSensorAvailability
import com.avyakta.sensorml.sensor.SensorRecordingService
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import kotlin.math.abs
import kotlin.math.sqrt

data class SensorUiState(
    val hardwareAvailability: HardwareSensorAvailability = HardwareSensorAvailability(),
    val isRecording: Boolean = false,
    val isPaused: Boolean = false,
    val currentSessionId: String = "",
    val sampleRateHz: Int = 20,
    val selectedVehicleType: String = "Car",
    val achievedRateHz: Double = 0.0,
    val activeElapsedMs: Long = 0L,
    val liveObservationCount: Int = 0,
    val gpsActive: Boolean = false,
    val gpsProviderStatus: String = "WAITING",
    val lastFinishedSessionId: String? = null,
    val selectedMlTab: Int = 0,
    val readings: List<SensorReading> = emptyList(),
    val manualReadings: List<SensorReading> = emptyList(),
    val sessions: List<RecordingSession> = emptyList(),
    val sessionIds: List<String> = emptyList(),
    val selectedSessionId: String? = null,
    val totalCount: Int = 0,
    val latestReading: SensorReading? = null,
    // ML - Clustering
    val clusterResults: List<ClusterResult> = emptyList(),
    val selectedK: Int = 3,
    // ML - Anomaly Detection (Isolation Forest + LOF)
    val anomalyEvents: List<AnomalyEvent> = emptyList(),
    val flaggedAnomalies: List<AnomalyEvent> = emptyList(),
    val trainedModels: List<TrainedModelMetadata> = emptyList(),
    val nTrees: Int = 300,
    val windowSizeSamples: Int = 40,
    val anomalyThreshold: Double = 0.72,
    val selectedFeatureSchema: FeatureSchema = FeatureSchema.V1_10D,
    val selectedConsensusMode: ConsensusMode = ConsensusMode.CALIBRATED_WEIGHTED,
    val usePrefixSessionAdaptation: Boolean = false,
    val lastMlLatencyMs: Long = 0L,
    val isRunningML: Boolean = false,
    val mlProgress: Float = 0f,
    val mlStatus: String = "",
    val roadQualityRating: RoadQualityRating? = null,
    val benchmarkRating: ModelBenchmarkRating? = null,
    // Live Real-Time ML Inference (active during recording & real-time dataset upload)
    val liveAnomalyScore: Double = 0.0,
    val liveSurfaceStatus: String = "Waiting for window...",
    val liveWindowRms: Double = 0.0,
    val liveAnomaliesDetected: Int = 0,
    // Real-Time Dataset Stream Upload
    val isStreamingDataset: Boolean = false,
    val streamProgress: Float = 0f,
    val streamUploadedRows: Int = 0,
    val streamTotalRows: Int = 0,
    val streamSessionId: String = "",
    val streamSpeedMultiplier: Int = 5,
    // Import
    val discoveredSchema: DiscoveredSchema? = null,
    val importStatus: ImportStatus = ImportStatus.Idle,
    val exportMessage: String? = null,
    val error: String? = null,
    // Live Sensor Telemetry
    val liveAx: Float = 0f,
    val liveAy: Float = 0f,
    val liveAz: Float = 0f,
    val liveLax: Float = 0f,
    val liveLay: Float = 0f,
    val liveLaz: Float = 0f,
    val liveMagnitude: Float = 0f,
    val liveGx: Float = 0f,
    val liveGy: Float = 0f,
    val liveGz: Float = 0f,
    val liveMx: Float = 0f,
    val liveMy: Float = 0f,
    val liveMz: Float = 0f,
    val liveRvX: Float = 0f,
    val liveRvY: Float = 0f,
    val liveRvZ: Float = 0f,
    val liveLat: Double = 0.0,
    val liveLon: Double = 0.0,
    val liveSpeed: Double = 0.0,
    val liveAlt: Double = 0.0
)

sealed class ImportStatus {
    object Idle : ImportStatus()
    object Loading : ImportStatus()
    data class Success(val count: Int, val errors: Int, val sessionId: String) : ImportStatus()
    data class Error(val message: String) : ImportStatus()
}

class SensorViewModel(application: Application) : AndroidViewModel(application) {

    private val db = AppDatabase.getDatabase(application)
    private val repository = SensorRepository(
        db.sensorReadingDao(),
        db.clusterResultDao(),
        db.recordingSessionDao(),
        db.anomalyEventDao(),
        db.trainedModelDao()
    )
    private val kMeansEngine = KMeansEngine()
    private val anomalyPipeline = RoadAnomalyPipeline()
    private val universalImporter = UniversalDatasetImporter()
    private val exporter = SessionExporter(application)

    private val _uiState = MutableStateFlow(
        SensorUiState(hardwareAvailability = SensorRecordingService.detectHardware(application))
    )
    val uiState: StateFlow<SensorUiState> = _uiState.asStateFlow()

    private var activeForest: IsolationForest? = null
    private var activeModelId: String = "live_bootstrap"
    private var streamJob: Job? = null
    private var lastLiveEvaluatedCount = 0
    private val liveWindowBuffer = ArrayDeque<SensorReading>(128)

    private val livePollingFlow = flow {
        while (true) {
            emit(Unit)
            delay(100L)
        }
    }

    init {
        viewModelScope.launch {
            repository.allReadings.collect { readings ->
                _uiState.update { it.copy(readings = readings, latestReading = readings.firstOrNull()) }
            }
        }
        viewModelScope.launch {
            repository.manualReadings.collect { manuals ->
                _uiState.update { it.copy(manualReadings = manuals) }
            }
        }
        viewModelScope.launch {
            repository.readingCount.collect { count ->
                _uiState.update { it.copy(totalCount = count) }
            }
        }
        viewModelScope.launch {
            repository.allSessions.collect { sessions ->
                _uiState.update { it.copy(sessions = sessions) }
            }
        }
        viewModelScope.launch {
            repository.sessionIds.collect { ids ->
                _uiState.update { it.copy(sessionIds = ids) }
            }
        }
        viewModelScope.launch {
            repository.allClusterResults.collect { results ->
                _uiState.update { it.copy(clusterResults = results) }
            }
        }
        viewModelScope.launch {
            repository.allAnomalyEvents.collect { events ->
                val rating = if (events.isNotEmpty()) RoadRatingEngine.computeRoadQuality(events) else null
                _uiState.update {
                    it.copy(
                        anomalyEvents = events,
                        flaggedAnomalies = events.filter { e -> e.isAnomaly },
                        roadQualityRating = rating
                    )
                }
            }
        }
        viewModelScope.launch {
            repository.trainedModels.collect { models ->
                if (models.isEmpty() || (models.size == 1 && (models[0].modelId == "mendeley_bus_v1" || models[0].modelId == "mendeley_bus_full486mb_v2"))) {
                    seedPretrainedMendeleyModel()
                } else {
                    _uiState.update { it.copy(trainedModels = models) }
                    val latest = models.firstOrNull()
                    if (latest != null && activeForest == null && File(latest.modelFilePath).exists()) {
                        withContext(Dispatchers.IO) {
                            try {
                                activeForest = IsolationForest.fromJson(File(latest.modelFilePath).readText())
                                activeModelId = latest.modelId
                            } catch (_: Exception) {}
                        }
                    }
                }
            }
        }

        // Poll live hardware state while recording service is running & score real-time sliding windows
        viewModelScope.launch {
            livePollingFlow.collect {
                if (SensorRecordingService.isRecording) {
                    val ax = SensorRecordingService.latestAx
                    val ay = SensorRecordingService.latestAy
                    val az = SensorRecordingService.latestAz
                    val mag = sqrt((ax * ax + ay * ay + az * az).toDouble()).toFloat()
                    val obsCount = SensorRecordingService.readingCount

                    val liveSample = SensorReading(
                        timestamp = System.currentTimeMillis(),
                        sessionId = SensorRecordingService.currentSessionId,
                        ax = (ax / 9.80665f).toDouble(),
                        ay = (ay / 9.80665f).toDouble(),
                        az = (az / 9.80665f).toDouble(),
                        lax = (SensorRecordingService.latestLax / 9.80665f).toDouble(),
                        lay = (SensorRecordingService.latestLay / 9.80665f).toDouble(),
                        laz = (SensorRecordingService.latestLaz / 9.80665f).toDouble(),
                        gx = SensorRecordingService.latestGx.toDouble(),
                        gy = SensorRecordingService.latestGy.toDouble(),
                        gz = SensorRecordingService.latestGz.toDouble(),
                        speed = SensorRecordingService.latestSpeed,
                        latitude = SensorRecordingService.latestLat,
                        longitude = SensorRecordingService.latestLon,
                        source = "sensor"
                    )

                    if (!SensorRecordingService.isPaused && obsCount != lastLiveEvaluatedCount) {
                        lastLiveEvaluatedCount = obsCount
                        liveWindowBuffer.addLast(liveSample)
                        val maxBuf = maxOf(80, _uiState.value.windowSizeSamples * 2)
                        while (liveWindowBuffer.size > maxBuf) liveWindowBuffer.removeFirst()

                        val winSize = _uiState.value.windowSizeSamples
                        if (liveWindowBuffer.size >= winSize && obsCount % (winSize / 2).coerceAtLeast(5) == 0) {
                            evaluateLiveWindow(liveWindowBuffer.toList().takeLast(winSize), obsCount / winSize)
                        }
                    }

                    _uiState.update { state ->
                        state.copy(
                            isRecording = true,
                            isPaused = SensorRecordingService.isPaused,
                            currentSessionId = SensorRecordingService.currentSessionId,
                            achievedRateHz = SensorRecordingService.achievedRateHz,
                            activeElapsedMs = SensorRecordingService.activeElapsedMs,
                            liveObservationCount = obsCount,
                            gpsActive = SensorRecordingService.gpsActive,
                            gpsProviderStatus = SensorRecordingService.gpsProviderStatus,
                            liveAx = ax / 9.80665f,
                            liveAy = ay / 9.80665f,
                            liveAz = az / 9.80665f,
                            liveLax = SensorRecordingService.latestLax / 9.80665f,
                            liveLay = SensorRecordingService.latestLay / 9.80665f,
                            liveLaz = SensorRecordingService.latestLaz / 9.80665f,
                            liveMagnitude = mag / 9.80665f,
                            liveGx = SensorRecordingService.latestGx,
                            liveGy = SensorRecordingService.latestGy,
                            liveGz = SensorRecordingService.latestGz,
                            liveMx = SensorRecordingService.latestMx,
                            liveMy = SensorRecordingService.latestMy,
                            liveMz = SensorRecordingService.latestMz,
                            liveRvX = SensorRecordingService.latestRvX,
                            liveRvY = SensorRecordingService.latestRvY,
                            liveRvZ = SensorRecordingService.latestRvZ,
                            liveLat = SensorRecordingService.latestLat,
                            liveLon = SensorRecordingService.latestLon,
                            liveSpeed = SensorRecordingService.latestSpeed,
                            liveAlt = SensorRecordingService.latestAlt
                        )
                    }
                } else if (_uiState.value.isRecording) {
                    _uiState.update { it.copy(isRecording = false, isPaused = false) }
                }
            }
        }
    }

    private fun evaluateLiveWindow(slice: List<SensorReading>, windowIdx: Int) {
        viewModelScope.launch(Dispatchers.Default) {
            try {
                val wf = FeatureExtractor.computeWindow(slice.last().sessionId, windowIdx, slice)
                val forest = activeForest
                if (forest != null && forest.isTrained) {
                    val schema = FeatureSchema.fromVersion(forest.schemaVersion)
                    val vec = wf.toFeatureVector(schema)
                    val score = forest.score(vec)
                    val threshold = _uiState.value.anomalyThreshold
                    val isAnom = score >= threshold
                    val label = if (isAnom) classifyHeuristic(wf) else "Normal Surface"

                    _uiState.update { st ->
                        st.copy(
                            liveAnomalyScore = score,
                            liveSurfaceStatus = label,
                            liveWindowRms = wf.rms,
                            liveAnomaliesDetected = if (isAnom) st.liveAnomaliesDetected + 1 else st.liveAnomaliesDetected
                        )
                    }

                    if (isAnom) {
                        val zVec = forest.standardize(vec)
                        val names = WindowFeatures.featureNamesFor(schema)
                        val contrib = zVec.indices
                            .map { i -> i to zVec[i] }
                            .sortedByDescending { abs(it.second) }
                            .take(3)
                            .joinToString(", ") { (idx, z) ->
                                "${names.getOrElse(idx) { "F$idx" }} (${if (z >= 0) "+" else ""}${"%.1f".format(z)}σ)"
                            }
                        val severity = when {
                            score >= maxOf(0.78, threshold + 0.16) -> "CRITICAL"
                            score >= maxOf(0.68, threshold + 0.08) -> "HIGH"
                            else -> "MEDIUM"
                        }
                        repository.insertAnomaly(
                            AnomalyEvent(
                                sessionId = wf.sessionId,
                                modelId = activeModelId,
                                windowStartMs = wf.startMs,
                                windowEndMs = wf.endMs,
                                sampleCount = wf.sampleCount,
                                iforestScore = score,
                                lofScore = 0.0,
                                consensusScore = score,
                                isAnomaly = true,
                                severity = severity,
                                heuristicType = label,
                                contributingFeatures = contrib,
                                rms = wf.rms,
                                stdDev = wf.stdDev,
                                variance = wf.variance,
                                peakAccel = wf.peakAccel,
                                peakToPeak = wf.peakToPeak,
                                signalEnergy = wf.signalEnergy,
                                skewness = wf.skewness,
                                kurtosis = wf.kurtosis,
                                latitude = wf.meanLat,
                                longitude = wf.meanLon,
                                speed = wf.meanSpeed
                            )
                        )
                    }
                } else {
                    // Auto-bootstrap Isolation Forest once enough baseline samples exist in DB
                    _uiState.update {
                        it.copy(
                            liveWindowRms = wf.rms,
                            liveSurfaceStatus = "Buffering baseline (train or load sample model for live scoring)"
                        )
                    }
                    val allStreams = repository.getTimeSeriesReadings()
                    val reqWin = _uiState.value.windowSizeSamples
                    if (allStreams.size >= maxOf(24, reqWin) && activeForest == null) {
                        val windows = FeatureExtractor.extractWindows(allStreams, reqWin, (reqWin / 2).coerceAtLeast(5))
                        if (windows.size >= 4) {
                            val schema = _uiState.value.selectedFeatureSchema
                            val newForest = IsolationForest(
                                nTrees = _uiState.value.nTrees,
                                subSampleSize = minOf(256, windows.size),
                                schemaVersion = schema.versionId,
                                featureNames = WindowFeatures.featureNamesFor(schema),
                                datasetVersion = "live_bootstrap"
                            )
                            newForest.fit(windows.map { it.toFeatureVector(schema) })
                            activeForest = newForest
                            activeModelId = "auto_live_${System.currentTimeMillis()}"
                        }
                    }
                }
            } catch (_: Exception) {}
        }
    }

    private fun classifyHeuristic(w: WindowFeatures): String = when {
        w.kurtosis > 2.0 && (w.skewness < -0.35 || w.rawDynamicPeakSigned < 0.0) -> "Pothole / Depression (Heuristic)"
        w.kurtosis > 1.5 && (w.skewness > 0.35 || w.rawDynamicPeakSigned > 0.0) -> "Bump / Speed Breaker (Heuristic)"
        w.rms > 0.15 && w.kurtosis <= 1.5 -> "Rough Road (Heuristic)"
        else -> "Unusual Vibration (Heuristic)"
    }

    // --- Recording Controls ---

    fun startRecording(sampleRateHz: Int = _uiState.value.sampleRateHz, vehicleType: String = _uiState.value.selectedVehicleType) {
        val sessionId = "rec_${System.currentTimeMillis()}"
        liveWindowBuffer.clear()
        lastLiveEvaluatedCount = 0
        val context = getApplication<Application>()
        val intent = Intent(context, SensorRecordingService::class.java).apply {
            action = SensorRecordingService.ACTION_START
            putExtra(SensorRecordingService.EXTRA_SESSION_ID, sessionId)
            putExtra(SensorRecordingService.EXTRA_SAMPLE_RATE_HZ, sampleRateHz)
            putExtra(SensorRecordingService.EXTRA_VEHICLE_TYPE, vehicleType)
        }
        context.startForegroundService(intent)
        _uiState.update {
            it.copy(
                isRecording = true,
                isPaused = false,
                currentSessionId = sessionId,
                sampleRateHz = sampleRateHz,
                selectedVehicleType = vehicleType,
                liveAnomaliesDetected = 0,
                liveAnomalyScore = 0.0,
                liveSurfaceStatus = "Collecting initial window..."
            )
        }
    }

    fun pauseRecording() {
        val context = getApplication<Application>()
        context.startService(Intent(context, SensorRecordingService::class.java).apply {
            action = SensorRecordingService.ACTION_PAUSE
        })
        _uiState.update { it.copy(isPaused = true) }
    }

    fun resumeRecording() {
        val context = getApplication<Application>()
        context.startService(Intent(context, SensorRecordingService::class.java).apply {
            action = SensorRecordingService.ACTION_RESUME
        })
        _uiState.update { it.copy(isPaused = false) }
    }

    fun stopRecording() {
        val finishedSid = _uiState.value.currentSessionId
        val context = getApplication<Application>()
        context.startService(Intent(context, SensorRecordingService::class.java).apply {
            action = SensorRecordingService.ACTION_STOP
        })
        _uiState.update { it.copy(isRecording = false, isPaused = false, lastFinishedSessionId = finishedSid) }

        // Automatically run Isolation Forest anomaly detection on the recorded session once final batch flushes
        if (finishedSid.isNotBlank()) {
            viewModelScope.launch {
                delay(500L)
                val count = repository.getReadingsBySession(finishedSid).size
                if (count >= 16) {
                    trainAndRunAnomalyDetection(finishedSid)
                }
            }
        }
    }

    fun refreshGpsRegistration() {
        if (SensorRecordingService.isRecording) {
            val context = getApplication<Application>()
            context.startService(Intent(context, SensorRecordingService::class.java).apply {
                action = SensorRecordingService.ACTION_REFRESH_GPS
            })
        }
    }

    fun selectMlTab(tab: Int) { _uiState.update { it.copy(selectedMlTab = tab) } }

    fun setSampleRate(hz: Int) { _uiState.update { it.copy(sampleRateHz = hz) } }
    fun setVehicleType(vehicle: String) { _uiState.update { it.copy(selectedVehicleType = vehicle) } }
    fun setSelectedK(k: Int) { _uiState.update { it.copy(selectedK = k) } }
    fun setNTrees(trees: Int) { _uiState.update { it.copy(nTrees = trees) } }
    fun setWindowSize(size: Int) { _uiState.update { it.copy(windowSizeSamples = size) } }
    fun setAnomalyThreshold(thresh: Double) { _uiState.update { it.copy(anomalyThreshold = thresh) } }
    fun setFeatureSchema(schema: FeatureSchema) { _uiState.update { it.copy(selectedFeatureSchema = schema) } }
    fun setConsensusMode(mode: ConsensusMode) { _uiState.update { it.copy(selectedConsensusMode = mode) } }
    fun setPrefixSessionAdaptation(enabled: Boolean) { _uiState.update { it.copy(usePrefixSessionAdaptation = enabled) } }
    fun setStreamSpeedMultiplier(mult: Int) { _uiState.update { it.copy(streamSpeedMultiplier = mult) } }
    fun selectSession(sessionId: String?) { _uiState.update { it.copy(selectedSessionId = sessionId) } }

    // --- Manual Data Entry (Create, Edit, Delete) ---

    fun saveManualReading(
        existingId: Long = 0L,
        timestampMs: Long = System.currentTimeMillis(),
        vehicleType: String,
        speed: Double,
        roadCondition: String,
        observedAnomalyType: String,
        ax: Double, ay: Double, az: Double,
        gx: Double, gy: Double, gz: Double,
        mx: Double, my: Double, mz: Double,
        lat: Double, lon: Double,
        notes: String,
        sessionId: String = "manual_log"
    ) {
        viewModelScope.launch {
            val magnitude = sqrt(ax * ax + ay * ay + az * az)
            val reading = SensorReading(
                id = existingId,
                timestamp = timestampMs,
                sessionId = sessionId,
                ax = ax, ay = ay, az = az,
                gx = gx, gy = gy, gz = gz,
                mx = mx, my = my, mz = mz,
                latitude = lat, longitude = lon,
                speed = speed,
                accelMagnitude = magnitude,
                source = "manual",
                vehicleType = vehicleType,
                roadCondition = roadCondition,
                observedAnomalyType = observedAnomalyType,
                notes = notes,
                label = observedAnomalyType
            )
            if (existingId > 0L) repository.updateReading(reading) else repository.insertReading(reading)

            val count = repository.getReadingsBySession(sessionId).size
            repository.upsertSession(
                RecordingSession(
                    sessionId = sessionId,
                    startTime = timestampMs,
                    endTime = timestampMs,
                    deviceModel = "${Build.MANUFACTURER} ${Build.MODEL}",
                    androidVersion = "Android ${Build.VERSION.RELEASE}",
                    availableSensors = "Manual Entry",
                    requestedRateHz = 0,
                    achievedRateHz = 0.0,
                    observationCount = count,
                    hasGps = lat != 0.0 || lon != 0.0,
                    vehicleType = vehicleType,
                    status = "MANUAL",
                    source = "manual",
                    notes = notes
                )
            )
        }
    }

    fun deleteReading(reading: SensorReading) {
        viewModelScope.launch { repository.deleteReading(reading) }
    }

    fun deleteSession(sessionId: String) {
        viewModelScope.launch { repository.deleteSession(sessionId) }
    }

    fun clearAllData() {
        stopRealtimeStream()
        activeForest = null
        viewModelScope.launch { repository.clearAllData() }
    }

    // --- Genuine On-Device ML: Isolation Forest + LOF Anomaly Detection ---

    fun trainAndRunAnomalyDetection(sessionId: String? = null) {
        val context = getApplication<Application>()
        viewModelScope.launch {
            _uiState.update { it.copy(isRunningML = true, mlProgress = 0.1f, mlStatus = "Segmenting sensor streams into windows...") }
            withContext(Dispatchers.Default) {
                try {
                    val readings = if (sessionId != null) {
                        repository.getReadingsBySession(sessionId)
                    } else {
                        repository.getTimeSeriesReadings()
                    }
                    val streamOnly = readings.filter { it.source != "manual" }
                    if (streamOnly.size < 16) {
                        _uiState.update {
                            it.copy(
                                isRunningML = false,
                                mlProgress = 0f,
                                mlStatus = "Need at least 16 continuous sensor/imported samples (manual entries alone cannot train time-window models).",
                                error = "Insufficient time-series sensor data (${streamOnly.size} samples). Record live sensor data or import a dataset first."
                            )
                        }
                        return@withContext
                    }

                    _uiState.update {
                        it.copy(
                            mlProgress = 0.35f,
                            mlStatus = "Extracting 10 statistical features & training Isolation Forest (${_uiState.value.nTrees} trees)..."
                        )
                    }

                    val modelDir = File(context.filesDir, "models")
                    val schema = _uiState.value.selectedFeatureSchema
                    val runResult = if (_uiState.value.usePrefixSessionAdaptation) {
                        anomalyPipeline.trainAdaptivePrefixAndScoreTail(
                            readings = streamOnly,
                            sessionScope = sessionId ?: "all_streams",
                            modelDir = modelDir,
                            adaptationFraction = 0.25,
                            nTrees = _uiState.value.nTrees,
                            windowSize = _uiState.value.windowSizeSamples,
                            stepSize = (_uiState.value.windowSizeSamples / 2).coerceAtLeast(1),
                            threshold = _uiState.value.anomalyThreshold,
                            schema = schema
                        )
                    } else {
                        anomalyPipeline.trainAndDetect(
                            readings = streamOnly,
                            sessionScope = sessionId ?: "all_streams",
                            modelDir = modelDir,
                            nTrees = _uiState.value.nTrees,
                            windowSize = _uiState.value.windowSizeSamples,
                            stepSize = (_uiState.value.windowSizeSamples / 2).coerceAtLeast(1),
                            threshold = _uiState.value.anomalyThreshold,
                            computeLof = true,
                            schema = schema,
                            consensusMode = _uiState.value.selectedConsensusMode
                        )
                    }

                    activeForest = runResult.forest
                    activeModelId = runResult.modelMetadata.modelId

                    _uiState.update { it.copy(mlProgress = 0.85f, mlStatus = "Saving ${schema.versionId} model & calibrated consensus events...") }

                    repository.upsertModel(runResult.modelMetadata)
                    repository.replaceAnomaliesForSession(sessionId, runResult.events)
                    runResult.readingScores.forEach { (rid, score) ->
                        if (rid > 0L) repository.updateReadingAnomalyScore(rid, score)
                    }

                    val m = runResult.modelMetadata
                    _uiState.update {
                        it.copy(
                            isRunningML = false,
                            mlProgress = 1f,
                            lastMlLatencyMs = runResult.processingLatencyMs,
                            mlStatus = "${m.adaptationMode} (${schema.versionId}) trained on ${m.totalWindowsTrained} windows in ${runResult.processingLatencyMs}ms. Flagged ${m.anomaliesFlagged} anomalies (mean: ${"%.3f".format(m.meanScore)}, max: ${"%.3f".format(m.maxScore)})."
                        )
                    }
                } catch (e: Exception) {
                    _uiState.update {
                        it.copy(
                            isRunningML = false,
                            mlProgress = 0f,
                            mlStatus = "ML error: ${e.message}",
                            error = e.message
                        )
                    }
                }
            }
        }
    }

    fun scoreWithLatestModel(sessionId: String? = null) {
        viewModelScope.launch {
            _uiState.update { it.copy(isRunningML = true, mlProgress = 0.15f, mlStatus = "Loading saved Isolation Forest model...") }
            withContext(Dispatchers.Default) {
                try {
                    val latestMeta = repository.getLatestModel()
                    if (latestMeta == null || !File(latestMeta.modelFilePath).exists()) {
                        _uiState.update {
                            it.copy(
                                isRunningML = false,
                                mlProgress = 0f,
                                mlStatus = "No saved Isolation Forest model found. Train a model first.",
                                error = "Train an Isolation Forest model first."
                            )
                        }
                        return@withContext
                    }
                    val forest = IsolationForest.fromJson(File(latestMeta.modelFilePath).readText())
                    activeForest = forest
                    activeModelId = latestMeta.modelId
                    val readings = if (sessionId != null) {
                        repository.getReadingsBySession(sessionId)
                    } else {
                        repository.getTimeSeriesReadings()
                    }
                    val runResult = anomalyPipeline.scoreWithExistingModel(
                        forest = forest,
                        modelMetadata = latestMeta,
                        readings = readings,
                        sessionScope = sessionId ?: "all_streams",
                        threshold = _uiState.value.anomalyThreshold,
                        consensusMode = _uiState.value.selectedConsensusMode
                    )
                    repository.replaceAnomaliesForSession(sessionId, runResult.events)
                    runResult.readingScores.forEach { (rid, score) ->
                        if (rid > 0L) repository.updateReadingAnomalyScore(rid, score)
                    }
                    val flagged = runResult.events.count { it.isAnomaly }
                    _uiState.update {
                        it.copy(
                            isRunningML = false,
                            mlProgress = 1f,
                            lastMlLatencyMs = runResult.processingLatencyMs,
                            mlStatus = "Scored ${runResult.events.size} windows (${runResult.schemaVersion}) in ${runResult.processingLatencyMs}ms: $flagged anomalies flagged."
                        )
                    }
                } catch (e: Exception) {
                    _uiState.update {
                        it.copy(isRunningML = false, mlProgress = 0f, error = e.message)
                    }
                }
            }
        }
    }

    // --- K-Means Clustering (Retained & Clearly Separated from Anomaly Detection) ---

    fun runKMeansClustering(sessionId: String? = null) {
        viewModelScope.launch {
            _uiState.update { it.copy(isRunningML = true, mlProgress = 0.1f, mlStatus = "Running K-Means++ clustering...") }
            withContext(Dispatchers.Default) {
                try {
                    val readings = if (sessionId != null) {
                        repository.getReadingsBySession(sessionId)
                    } else {
                        repository.getAllReadings()
                    }
                    if (readings.size < 10) {
                        _uiState.update {
                            it.copy(
                                isRunningML = false,
                                mlStatus = "Need at least 10 observations for K-Means.",
                                error = "Need at least 10 observations for clustering."
                            )
                        }
                        return@withContext
                    }

                    val featureVectors = readings.map { r ->
                        doubleArrayOf(r.ax, r.ay, r.az, r.speed, r.altitude)
                    }
                    val k = _uiState.value.selectedK
                    val result = kMeansEngine.cluster(featureVectors, minOf(k, readings.size))

                    readings.forEachIndexed { i, reading ->
                        repository.updateClusterAssignment(reading.id, result.assignments[i])
                    }

                    val clusterSizes = (0 until result.k).map { c -> result.assignments.count { it == c } }
                    val centroidsJson = buildString {
                        append("[")
                        result.centroids.forEachIndexed { i, c ->
                            if (i > 0) append(",")
                            append("{\"ax\":${"%.4f".format(c[0])},\"ay\":${"%.4f".format(c[1])},\"az\":${"%.4f".format(c[2])},\"speed\":${"%.4f".format(c[3])},\"alt\":${"%.4f".format(c[4])}}")
                        }
                        append("]")
                    }

                    repository.insertClusterResult(
                        ClusterResult(
                            sessionId = sessionId ?: "all",
                            k = result.k,
                            totalPoints = readings.size,
                            iterations = result.iterations,
                            inertia = result.inertia,
                            silhouetteScore = result.silhouetteScore,
                            centroidsJson = centroidsJson,
                            clusterSizes = clusterSizes.joinToString(","),
                            featureNames = "ax,ay,az,speed,altitude"
                        )
                    )

                    _uiState.update {
                        it.copy(
                            isRunningML = false,
                            mlProgress = 1f,
                            mlStatus = "K-Means complete (k=${result.k}): Silhouette ${"%.3f".format(result.silhouetteScore)}, Iterations ${result.iterations}"
                        )
                    }
                } catch (e: Exception) {
                    _uiState.update {
                        it.copy(isRunningML = false, mlProgress = 0f, error = e.message)
                    }
                }
            }
        }
    }

    fun findOptimalK(sessionId: String? = null) {
        viewModelScope.launch {
            _uiState.update { it.copy(isRunningML = true, mlStatus = "Running Elbow Analysis...") }
            withContext(Dispatchers.Default) {
                try {
                    val readings = if (sessionId != null) {
                        repository.getReadingsBySession(sessionId)
                    } else {
                        repository.getAllReadings()
                    }
                    if (readings.size < 6) {
                        _uiState.update { it.copy(isRunningML = false, mlStatus = "Need at least 6 points for Elbow method.") }
                        return@withContext
                    }
                    val features = readings.map { r -> doubleArrayOf(r.ax, r.ay, r.az, r.speed, r.altitude) }
                    val optK = kMeansEngine.findOptimalK(features, 6)
                    _uiState.update {
                        it.copy(isRunningML = false, selectedK = optK, mlStatus = "Elbow method suggests k = $optK")
                    }
                } catch (e: Exception) {
                    _uiState.update { it.copy(isRunningML = false, error = e.message) }
                }
            }
        }
    }

    // --- Universal Dynamic Dataset Import (CSV, TXT, JSON, ZIP) + Real-Time Stream Upload ---

    fun inspectDatasetUri(uri: Uri) {
        val context = getApplication<Application>()
        viewModelScope.launch {
            _uiState.update { it.copy(importStatus = ImportStatus.Loading) }
            withContext(Dispatchers.IO) {
                try {
                    val schema = universalImporter.preserveAndInspectSchema(context, uri)
                    _uiState.update {
                        it.copy(discoveredSchema = schema, importStatus = ImportStatus.Idle)
                    }
                } catch (e: Exception) {
                    _uiState.update {
                        it.copy(importStatus = ImportStatus.Error(e.message ?: "Schema inspection failed"))
                    }
                }
            }
        }
    }

    fun confirmImportWithMapping(customMapping: Map<String, String>, autoRunMl: Boolean = true) {
        val schema = _uiState.value.discoveredSchema ?: return
        viewModelScope.launch {
            _uiState.update { it.copy(importStatus = ImportStatus.Loading) }
            val importedSessionId: String? = withContext(Dispatchers.IO) {
                try {
                    val file = File(schema.preservedFilePath)
                    val sessionId = "import_${System.currentTimeMillis()}"
                    val res = universalImporter.importPreservedFile(file, schema.format, customMapping, sessionId)
                    if (res.readings.isNotEmpty()) {
                        repository.insertReadings(res.readings)
                        repository.upsertSession(
                            RecordingSession(
                                sessionId = sessionId,
                                startTime = res.readings.first().timestamp,
                                endTime = res.readings.last().timestamp,
                                deviceModel = "Imported (${schema.format})",
                                androidVersion = schema.fileName,
                                availableSensors = res.detectedColumns.joinToString(", "),
                                requestedRateHz = 0,
                                achievedRateHz = 0.0,
                                observationCount = res.successCount,
                                hasGps = res.readings.any { it.latitude != 0.0 || it.longitude != 0.0 },
                                vehicleType = "Imported",
                                status = "IMPORTED",
                                source = "import",
                                originalFilePath = schema.preservedFilePath
                            )
                        )
                    }
                    _uiState.update {
                        it.copy(
                            discoveredSchema = null,
                            importStatus = ImportStatus.Success(res.successCount, res.errors.size, sessionId)
                        )
                    }
                    if (res.readings.size >= 16) sessionId else null
                } catch (e: Exception) {
                    _uiState.update {
                        it.copy(importStatus = ImportStatus.Error(e.message ?: "Import failed"))
                    }
                    null
                }
            }
            if (autoRunMl && importedSessionId != null) {
                trainAndRunAnomalyDetection(importedSessionId)
            }
        }
    }

    fun startRealtimeDatasetStream(customMapping: Map<String, String>) {
        val schema = _uiState.value.discoveredSchema ?: return
        viewModelScope.launch(Dispatchers.IO) {
            try {
                val file = File(schema.preservedFilePath)
                val sessionId = "rt_upload_${System.currentTimeMillis()}"
                val res = universalImporter.importPreservedFile(file, schema.format, customMapping, sessionId)
                if (res.readings.isEmpty()) {
                    _uiState.update { it.copy(importStatus = ImportStatus.Error("No valid rows found to stream.")) }
                    return@launch
                }
                _uiState.update { it.copy(discoveredSchema = null) }
                launchStreamReplay(res.readings, sessionId, schema.fileName, schema.format)
            } catch (e: Exception) {
                _uiState.update { it.copy(importStatus = ImportStatus.Error(e.message ?: "Stream upload failed")) }
            }
        }
    }

    fun startRealtimeSampleStream() {
        val context = getApplication<Application>()
        viewModelScope.launch(Dispatchers.IO) {
            try {
                val sessionId = "rt_sample_${System.currentTimeMillis()}"
                val res = context.assets.open("sample_road_dataset.csv").use { stream ->
                    universalImporter.importStreamDirect(stream, "sample_road_dataset.csv", sessionId)
                }
                if (res.readings.isNotEmpty()) {
                    launchStreamReplay(res.readings, sessionId, "sample_road_dataset.csv", "CSV")
                }
            } catch (e: Exception) {
                _uiState.update { it.copy(importStatus = ImportStatus.Error(e.message ?: "Stream failed")) }
            }
        }
    }

    private fun launchStreamReplay(
        rows: List<SensorReading>,
        sessionId: String,
        displayName: String,
        format: String
    ) {
        streamJob?.cancel()
        val context = getApplication<Application>()
        val modelDir = File(context.filesDir, "models")

        streamJob = viewModelScope.launch(Dispatchers.Default) {
            val total = rows.size
            val windowSize = _uiState.value.windowSizeSamples
            val step = (windowSize / 2).coerceAtLeast(5)
            val buffer = mutableListOf<SensorReading>()
            val allAnomalies = mutableListOf<AnomalyEvent>()
            val batch = mutableListOf<SensorReading>()

            repository.upsertSession(
                RecordingSession(
                    sessionId = sessionId,
                    startTime = System.currentTimeMillis(),
                    deviceModel = "Real-Time Upload ($format)",
                    androidVersion = displayName,
                    availableSensors = "Streaming Dataset + Live Isolation Forest",
                    requestedRateHz = 10,
                    achievedRateHz = 10.0 * _uiState.value.streamSpeedMultiplier,
                    observationCount = 0,
                    hasGps = rows.any { it.latitude != 0.0 || it.longitude != 0.0 },
                    vehicleType = "Stream",
                    status = "STREAMING",
                    source = "import"
                )
            )

            _uiState.update {
                it.copy(
                    isStreamingDataset = true,
                    streamProgress = 0f,
                    streamUploadedRows = 0,
                    streamTotalRows = total,
                    streamSessionId = sessionId,
                    liveAnomaliesDetected = 0,
                    liveSurfaceStatus = "Streaming dataset & warming up Isolation Forest..."
                )
            }

            rows.forEachIndexed { idx, raw ->
                val now = System.currentTimeMillis()
                val item = raw.copy(timestamp = now, sessionId = sessionId)
                buffer.add(item)
                batch.add(item)

                // Update live telemetry gauges in real time
                _uiState.update { st ->
                    st.copy(
                        streamUploadedRows = idx + 1,
                        streamProgress = (idx + 1).toFloat() / total.toFloat(),
                        liveAx = item.ax.toFloat(),
                        liveAy = item.ay.toFloat(),
                        liveAz = item.az.toFloat(),
                        liveMagnitude = item.accelMagnitude.toFloat(),
                        liveGx = item.gx.toFloat(),
                        liveGy = item.gy.toFloat(),
                        liveGz = item.gz.toFloat(),
                        liveLat = item.latitude,
                        liveLon = item.longitude,
                        liveSpeed = item.speed,
                        liveAlt = item.altitude
                    )
                }

                // Persist to Room every 10 streamed observations
                if (batch.size >= 10 || idx == total - 1) {
                    repository.insertReadings(batch.toList())
                    batch.clear()
                }

                // Bootstrap Isolation Forest on first 60 streamed samples if no model is loaded yet
                if (buffer.size == 60 && activeForest == null) {
                    val initWins = FeatureExtractor.extractWindows(buffer, windowSize, step)
                    if (initWins.size >= 4) {
                        val f = IsolationForest(nTrees = _uiState.value.nTrees, subSampleSize = minOf(256, initWins.size))
                        f.fit(initWins.map { it.toFeatureVector() })
                        activeForest = f
                        activeModelId = "rt_stream_${System.currentTimeMillis()}"
                    }
                }

                // Run real-time sliding-window Isolation Forest inference
                if (buffer.size >= windowSize && (idx + 1) % step == 0) {
                    val slice = buffer.takeLast(windowSize)
                    val wf = FeatureExtractor.computeWindow(sessionId, idx / step, slice)
                    val forest = activeForest
                    if (forest != null && forest.isTrained) {
                        val score = forest.score(wf.toFeatureVector())
                        val threshold = _uiState.value.anomalyThreshold
                        val isAnom = score >= threshold
                        val heuristic = if (isAnom) classifyHeuristic(wf) else "Normal Surface"

                        _uiState.update { st ->
                            st.copy(
                                liveAnomalyScore = score,
                                liveSurfaceStatus = heuristic,
                                liveWindowRms = wf.rms,
                                liveAnomaliesDetected = if (isAnom) st.liveAnomaliesDetected + 1 else st.liveAnomaliesDetected
                            )
                        }

                        if (isAnom) {
                            val zVec = forest.standardize(wf.toFeatureVector())
                            val contrib = zVec.indices
                                .map { i -> i to zVec[i] }
                                .sortedByDescending { abs(it.second) }
                                .take(3)
                                .joinToString(", ") { (fIdx, z) ->
                                    "${WindowFeatures.FEATURE_NAMES.getOrElse(fIdx) { "F$fIdx" }} (${if (z >= 0) "+" else ""}${"%.1f".format(z)}σ)"
                                }
                            val severity = when {
                                score >= maxOf(0.78, threshold + 0.16) -> "CRITICAL"
                                score >= maxOf(0.68, threshold + 0.08) -> "HIGH"
                                else -> "MEDIUM"
                            }
                            allAnomalies.add(
                                AnomalyEvent(
                                    sessionId = sessionId,
                                    modelId = activeModelId,
                                    windowStartMs = wf.startMs,
                                    windowEndMs = wf.endMs,
                                    sampleCount = wf.sampleCount,
                                    iforestScore = score,
                                    lofScore = 0.0,
                                    isAnomaly = true,
                                    severity = severity,
                                    heuristicType = heuristic,
                                    contributingFeatures = contrib,
                                    rms = wf.rms,
                                    stdDev = wf.stdDev,
                                    variance = wf.variance,
                                    peakAccel = wf.peakAccel,
                                    peakToPeak = wf.peakToPeak,
                                    signalEnergy = wf.signalEnergy,
                                    skewness = wf.skewness,
                                    kurtosis = wf.kurtosis,
                                    latitude = wf.meanLat,
                                    longitude = wf.meanLon,
                                    speed = wf.meanSpeed
                                )
                            )
                            repository.replaceAnomaliesForSession(sessionId, allAnomalies.toList())
                        }
                    }
                }

                // Real-time pacing delay
                val mult = _uiState.value.streamSpeedMultiplier.coerceIn(1, 50)
                delay((100L / mult).coerceAtLeast(2L))
            }

            // Final full-session Isolation Forest + LOF refinement
            if (buffer.size >= 16) {
                val finalRes = anomalyPipeline.trainAndDetect(
                    readings = buffer,
                    sessionScope = sessionId,
                    modelDir = modelDir,
                    nTrees = _uiState.value.nTrees,
                    windowSize = windowSize,
                    stepSize = step,
                    threshold = _uiState.value.anomalyThreshold,
                    computeLof = true
                )
                activeForest = finalRes.forest
                activeModelId = finalRes.modelMetadata.modelId
                repository.upsertModel(finalRes.modelMetadata)
                repository.replaceAnomaliesForSession(sessionId, finalRes.events)
            }

            repository.upsertSession(
                RecordingSession(
                    sessionId = sessionId,
                    startTime = rows.first().timestamp,
                    endTime = System.currentTimeMillis(),
                    deviceModel = "Real-Time Upload ($format)",
                    androidVersion = displayName,
                    availableSensors = "Streamed + Isolation Forest + LOF",
                    requestedRateHz = 10,
                    achievedRateHz = 10.0 * _uiState.value.streamSpeedMultiplier,
                    observationCount = total,
                    hasGps = rows.any { it.latitude != 0.0 || it.longitude != 0.0 },
                    vehicleType = "Stream",
                    status = "COMPLETED",
                    source = "import"
                )
            )

            _uiState.update {
                it.copy(
                    isStreamingDataset = false,
                    importStatus = ImportStatus.Success(total, 0, sessionId)
                )
            }
        }
    }

    fun stopRealtimeStream() {
        streamJob?.cancel()
        streamJob = null
        _uiState.update { it.copy(isStreamingDataset = false) }
    }

    fun cancelSchemaPreview() {
        _uiState.update { it.copy(discoveredSchema = null) }
    }

    fun importBundledSampleDataset(autoRunMl: Boolean = true) {
        val context = getApplication<Application>()
        viewModelScope.launch {
            _uiState.update { it.copy(importStatus = ImportStatus.Loading) }
            val importedSessionId: String? = withContext(Dispatchers.IO) {
                try {
                    val sessionId = "sample_road_${System.currentTimeMillis()}"
                    val res = context.assets.open("sample_road_dataset.csv").use { stream ->
                        universalImporter.importStreamDirect(stream, "sample_road_dataset.csv", sessionId)
                    }
                    if (res.readings.isNotEmpty()) {
                        repository.insertReadings(res.readings)
                        repository.upsertSession(
                            RecordingSession(
                                sessionId = sessionId,
                                startTime = res.readings.first().timestamp,
                                endTime = res.readings.last().timestamp,
                                deviceModel = "Sample Road Telemetry",
                                androidVersion = "sample_road_dataset.csv",
                                availableSensors = "Accelerometer, GPS, Speed, Altitude",
                                requestedRateHz = 10,
                                achievedRateHz = 10.0,
                                observationCount = res.successCount,
                                hasGps = true,
                                vehicleType = "Car",
                                status = "IMPORTED",
                                source = "import"
                            )
                        )
                    }
                    _uiState.update {
                        it.copy(importStatus = ImportStatus.Success(res.successCount, res.errors.size, sessionId))
                    }
                    if (res.readings.size >= 16) sessionId else null
                } catch (e: Exception) {
                    _uiState.update { it.copy(importStatus = ImportStatus.Error(e.message ?: "Failed to load sample")) }
                    null
                }
            }
            if (autoRunMl && importedSessionId != null) {
                trainAndRunAnomalyDetection(importedSessionId)
            }
        }
    }

    // --- Export (CSV & ZIP) ---

    fun exportSessionCsv(sessionId: String) {
        viewModelScope.launch {
            withContext(Dispatchers.IO) {
                try {
                    val readings = repository.getReadingsBySession(sessionId)
                    val session = repository.getSessionById(sessionId)
                    val file = exporter.exportReadingsCsv(sessionId, readings, session)
                    _uiState.update { it.copy(exportMessage = "Exported CSV: ${file.name}") }
                    exporter.shareFile(file, "text/csv")
                } catch (e: Exception) {
                    _uiState.update { it.copy(error = "Export failed: ${e.message}") }
                }
            }
        }
    }

    fun exportSessionZip(sessionId: String) {
        viewModelScope.launch {
            withContext(Dispatchers.IO) {
                try {
                    val readings = repository.getReadingsBySession(sessionId)
                    val session = repository.getSessionById(sessionId)
                    val anomalies = _uiState.value.anomalyEvents
                    val file = exporter.exportSessionZip(sessionId, readings, anomalies, session)
                    _uiState.update { it.copy(exportMessage = "Exported ZIP: ${file.name}") }
                    exporter.shareFile(file, "application/zip")
                } catch (e: Exception) {
                    _uiState.update { it.copy(error = "ZIP export failed: ${e.message}") }
                }
            }
        }
    }

    fun exportAnomaliesCsv() {
        viewModelScope.launch {
            withContext(Dispatchers.IO) {
                try {
                    val file = exporter.exportAnomaliesCsv(_uiState.value.anomalyEvents)
                    _uiState.update { it.copy(exportMessage = "Exported Anomalies: ${file.name}") }
                    exporter.shareFile(file, "text/csv")
                } catch (e: Exception) {
                    _uiState.update { it.copy(error = "Export failed: ${e.message}") }
                }
            }
        }
    }

    fun exportExperimentJson() {
        viewModelScope.launch {
            withContext(Dispatchers.IO) {
                try {
                    val st = _uiState.value
                    val latestModel = repository.getLatestModel()
                    val session = st.selectedSessionId?.let { repository.getSessionById(it) } ?: st.sessions.firstOrNull()
                    val file = exporter.exportExperimentReportJson(session, latestModel, st.anomalyEvents, st.lastMlLatencyMs)
                    _uiState.update { it.copy(exportMessage = "Exported Experiment JSON: ${file.name}") }
                    exporter.shareFile(file, "application/json")
                } catch (e: Exception) {
                    _uiState.update { it.copy(error = "Experiment export failed: ${e.message}") }
                }
            }
        }
    }

    fun clearError() { _uiState.update { it.copy(error = null) } }
    fun clearImportStatus() { _uiState.update { it.copy(importStatus = ImportStatus.Idle) } }
    fun clearExportMessage() { _uiState.update { it.copy(exportMessage = null) } }

    private fun seedPretrainedMendeleyModel() {
        val context = getApplication<Application>()
        viewModelScope.launch(Dispatchers.IO) {
            try {
                val modelDir = File(context.filesDir, "models").apply { mkdirs() }
                val targetFile = File(modelDir, "mendeley_clean20hz_v3.json")
                if (!targetFile.exists()) {
                    context.assets.open("mendeley_pretrained_iforest.json").use { inp ->
                        targetFile.outputStream().use { out -> inp.copyTo(out) }
                    }
                }
                val forest = IsolationForest.fromJson(targetFile.readText())
                activeForest = forest
                activeModelId = "mendeley_clean20hz_v3"
                repository.upsertModel(
                    TrainedModelMetadata(
                        modelId = "mendeley_clean20hz_v3",
                        trainingSessionScope = "Mendeley 20Hz Deduplicated (Kolkata/Bhubaneswar)",
                        schemaVersion = forest.schemaVersion,
                        datasetVersion = forest.datasetVersion,
                        adaptationMode = "GLOBAL_PRETRAINED",
                        nTrees = forest.nTrees,
                        subSampleSize = forest.trainingSampleSize,
                        windowSizeSamples = 40,
                        stepSizeSamples = 20,
                        totalWindowsTrained = 30085,
                        totalObservationsUsed = 1834531,
                        anomalyThreshold = 0.72,
                        meanScore = 0.45,
                        maxScore = 0.88,
                        anomaliesFlagged = 0,
                        modelFilePath = targetFile.absolutePath,
                        featureNames = forest.featureNames.joinToString(",")
                    )
                )
            } catch (_: Exception) {}
        }
    }

    fun importAndRateMendeleyBenchmark() {
        val context = getApplication<Application>()
        viewModelScope.launch {
            _uiState.update { it.copy(isRunningML = true, mlProgress = 0.15f, mlStatus = "Loading Mendeley Indian Bus tagged benchmark...") }
            withContext(Dispatchers.IO) {
                try {
                    val sessionId = "mendeley_bench_${System.currentTimeMillis()}"
                    val res = context.assets.open("mendeley_indian_roads_benchmark.csv").use { stream ->
                        universalImporter.importStreamDirect(stream, "mendeley_indian_roads_benchmark.csv", sessionId)
                    }
                    repository.insertReadings(res.readings)
                    val savedReadings = repository.getReadingsBySession(sessionId)

                    repository.upsertSession(
                        RecordingSession(
                            sessionId = sessionId,
                            startTime = savedReadings.first().timestamp,
                            endTime = savedReadings.last().timestamp,
                            deviceModel = "Mendeley Dataset (10.17632/92yrxtv5gn.1)",
                            androidVersion = "Indian Cities Public Bus",
                            availableSensors = "Accelerometer (Tagged: Pothole, Bumper, BrokenRoad, Normal)",
                            requestedRateHz = 20,
                            achievedRateHz = 20.0,
                            observationCount = savedReadings.size,
                            hasGps = false,
                            vehicleType = "Bus",
                            status = "BENCHMARK",
                            source = "import"
                        )
                    )

                    _uiState.update { it.copy(mlProgress = 0.55f, mlStatus = "Evaluating pre-trained Mendeley Isolation Forest & computing ratings...") }

                    val forest = activeForest ?: IsolationForest.fromJson(
                        context.assets.open("mendeley_pretrained_iforest.json").bufferedReader().readText()
                    ).also {
                        activeForest = it
                    }

                    val rating = RoadRatingEngine.benchmarkLabeledDataset(
                        datasetName = "Mendeley Indian Bus (Durgapur Tagged)",
                        readings = savedReadings,
                        forest = forest,
                        windowSize = 20,
                        stepSize = 10,
                        threshold = _uiState.value.anomalyThreshold
                    )

                    // Also store scored anomaly events so Results tab shows all detected Mendeley anomalies
                    val latestMeta = repository.getLatestModel() ?: TrainedModelMetadata(
                        modelId = "mendeley_bus_v1",
                        modelFilePath = File(context.filesDir, "models/mendeley_bus_v1.json").absolutePath
                    )
                    val scored = anomalyPipeline.scoreWithExistingModel(
                        forest = forest,
                        modelMetadata = latestMeta,
                        readings = savedReadings,
                        sessionScope = sessionId,
                        threshold = _uiState.value.anomalyThreshold,
                        computeLof = true
                    )
                    repository.replaceAnomaliesForSession(sessionId, scored.events)

                    _uiState.update {
                        it.copy(
                            isRunningML = false,
                            mlProgress = 1f,
                            benchmarkRating = rating,
                            selectedMlTab = 1,
                            mlStatus = "Mendeley Rating: Grade ${rating.modelGrade} (F1=${"%.3f".format(rating.f1Score)}, Recall=${"%.1f".format(rating.recall * 100)}%, Road=${rating.roadQuality.scoreOutOf100}/100)"
                        )
                    }
                } catch (e: Exception) {
                    _uiState.update {
                        it.copy(isRunningML = false, mlProgress = 0f, error = "Mendeley benchmark failed: ${e.message}")
                    }
                }
            }
        }
    }
}
