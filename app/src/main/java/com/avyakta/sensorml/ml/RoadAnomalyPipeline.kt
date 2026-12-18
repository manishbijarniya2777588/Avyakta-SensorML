package com.avyakta.sensorml.ml

import com.avyakta.sensorml.data.model.AnomalyEvent
import com.avyakta.sensorml.data.model.SensorReading
import com.avyakta.sensorml.data.model.TrainedModelMetadata
import java.io.File
import java.util.UUID
import kotlin.math.abs

data class AnomalyDetectionRunResult(
    val modelMetadata: TrainedModelMetadata,
    val events: List<AnomalyEvent>,
    val forest: IsolationForest,
    val readingScores: Map<Long, Double>
)

/**
 * End-to-end Unsupervised Road Anomaly Detection Pipeline:
 * 1. Filters out manual-only isolated observations (which lack continuous time-series structure)
 * 2. Segments sensor stream into sliding windows
 * 3. Extracts 10 statistical time-domain features (RMS, StdDev, Variance, Peak, Peak-to-Peak, Energy, Skewness, Kurtosis, Gyro RMS, Speed)
 * 4. Trains or scores using genuine Isolation Forest + Local Outlier Factor comparison
 * 5. Produces heuristic surface interpretations + severity + contributing feature z-scores
 */
class RoadAnomalyPipeline {

    fun trainAndDetect(
        readings: List<SensorReading>,
        sessionScope: String,
        modelDir: File,
        nTrees: Int = 100,
        windowSize: Int = 20,
        stepSize: Int = 10,
        threshold: Double = 0.60,
        computeLof: Boolean = true
    ): AnomalyDetectionRunResult {
        val streamReadings = readings.filter { it.source != "manual" }
        require(streamReadings.size >= 16) {
            "Need at least 16 time-series sensor or imported readings (manual entries alone are insufficient for time-window ML training)."
        }

        val windows = FeatureExtractor.extractWindows(streamReadings, windowSize, stepSize)
        require(windows.size >= 4) {
            "Insufficient segmented windows (${windows.size}). Record or import more continuous data."
        }

        val vectors = windows.map { it.toFeatureVector() }
        val forest = IsolationForest(nTrees = nTrees, subSampleSize = minOf(256, vectors.size))
        forest.fit(vectors)

        val modelId = "iforest_${System.currentTimeMillis()}"
        if (!modelDir.exists()) modelDir.mkdirs()
        val modelFile = File(modelDir, "$modelId.json")
        modelFile.writeText(forest.toJson())

        return scoreWithModel(
            forest = forest,
            modelId = modelId,
            modelFilePath = modelFile.absolutePath,
            windows = windows,
            sessionScope = sessionScope,
            windowSize = windowSize,
            stepSize = stepSize,
            totalObs = streamReadings.size,
            threshold = threshold,
            computeLof = computeLof
        )
    }

    fun scoreWithExistingModel(
        forest: IsolationForest,
        modelMetadata: TrainedModelMetadata,
        readings: List<SensorReading>,
        sessionScope: String,
        threshold: Double = modelMetadata.anomalyThreshold,
        computeLof: Boolean = true
    ): AnomalyDetectionRunResult {
        val streamReadings = readings.filter { it.source != "manual" }
        require(streamReadings.size >= 4) { "Need at least 4 continuous sensor readings to score." }
        val windows = FeatureExtractor.extractWindows(
            streamReadings,
            modelMetadata.windowSizeSamples,
            modelMetadata.stepSizeSamples
        )
        require(windows.isNotEmpty()) { "Could not segment readings into feature windows." }

        return scoreWithModel(
            forest = forest,
            modelId = modelMetadata.modelId,
            modelFilePath = modelMetadata.modelFilePath,
            windows = windows,
            sessionScope = sessionScope,
            windowSize = modelMetadata.windowSizeSamples,
            stepSize = modelMetadata.stepSizeSamples,
            totalObs = streamReadings.size,
            threshold = threshold,
            computeLof = computeLof
        )
    }

    private fun scoreWithModel(
        forest: IsolationForest,
        modelId: String,
        modelFilePath: String,
        windows: List<WindowFeatures>,
        sessionScope: String,
        windowSize: Int,
        stepSize: Int,
        totalObs: Int,
        threshold: Double,
        computeLof: Boolean
    ): AnomalyDetectionRunResult {
        val vectors = windows.map { it.toFeatureVector() }
        val standardized = vectors.map { forest.standardize(it) }

        val lofScores = if (computeLof && standardized.size in 4..1500) {
            LocalOutlierFactor(kNeighbors = minOf(10, standardized.size - 1)).computeScores(standardized)
        } else {
            DoubleArray(windows.size) { 0.0 }
        }

        val readingMaxScore = mutableMapOf<Long, Double>()
        val events = mutableListOf<AnomalyEvent>()

        var scoreSum = 0.0
        var maxScore = 0.0
        var anomalyCount = 0

        windows.forEachIndexed { idx, w ->
            val ifScore = forest.score(vectors[idx])
            val lof = lofScores[idx]
            val isAnomaly = ifScore >= threshold

            scoreSum += ifScore
            if (ifScore > maxScore) maxScore = ifScore
            if (isAnomaly) anomalyCount++

            for (rid in w.readingIds) {
                val prev = readingMaxScore[rid] ?: -1.0
                if (ifScore > prev) readingMaxScore[rid] = ifScore
            }

            val zVec = standardized[idx]
            val contributing = buildContributingFeatures(zVec)
            val severity = classifySeverity(ifScore, threshold)
            val heuristic = if (isAnomaly) interpretHeuristicType(w) else "Normal Surface"

            events.add(
                AnomalyEvent(
                    sessionId = w.sessionId,
                    modelId = modelId,
                    windowStartMs = w.startMs,
                    windowEndMs = w.endMs,
                    sampleCount = w.sampleCount,
                    iforestScore = ifScore,
                    lofScore = lof,
                    isAnomaly = isAnomaly,
                    severity = severity,
                    heuristicType = heuristic,
                    contributingFeatures = contributing,
                    rms = w.rms,
                    stdDev = w.stdDev,
                    variance = w.variance,
                    peakAccel = w.peakAccel,
                    peakToPeak = w.peakToPeak,
                    signalEnergy = w.signalEnergy,
                    skewness = w.skewness,
                    kurtosis = w.kurtosis,
                    latitude = w.meanLat,
                    longitude = w.meanLon,
                    speed = w.meanSpeed
                )
            )
        }

        val meta = TrainedModelMetadata(
            modelId = modelId,
            trainingSessionScope = sessionScope,
            nTrees = forest.nTrees,
            subSampleSize = forest.trainingSampleSize,
            windowSizeSamples = windowSize,
            stepSizeSamples = stepSize,
            totalWindowsTrained = windows.size,
            totalObservationsUsed = totalObs,
            anomalyThreshold = threshold,
            meanScore = scoreSum / windows.size.toDouble(),
            maxScore = maxScore,
            anomaliesFlagged = anomalyCount,
            modelFilePath = modelFilePath
        )

        return AnomalyDetectionRunResult(
            modelMetadata = meta,
            events = events.sortedByDescending { it.iforestScore },
            forest = forest,
            readingScores = readingMaxScore
        )
    }

    private fun buildContributingFeatures(zVec: DoubleArray): String {
        val names = WindowFeatures.FEATURE_NAMES
        val ranked = zVec.indices
            .map { i -> i to zVec[i] }
            .sortedByDescending { abs(it.second) }
            .take(3)
            .filter { abs(it.second) >= 0.5 }

        if (ranked.isEmpty()) return "Uniform multi-feature baseline"
        return ranked.joinToString(", ") { (idx, z) ->
            val sign = if (z >= 0) "+" else ""
            "${names.getOrElse(idx) { "F$idx" }} ($sign${"%.1f".format(z)}σ)"
        }
    }

    private fun classifySeverity(score: Double, threshold: Double): String {
        return when {
            score >= maxOf(0.78, threshold + 0.16) -> "CRITICAL"
            score >= maxOf(0.68, threshold + 0.08) -> "HIGH"
            score >= threshold -> "MEDIUM"
            else -> "LOW"
        }
    }

    /**
     * Heuristic interpretation only — not validated ground-truth labels.
     */
    private fun interpretHeuristicType(w: WindowFeatures): String {
        return when {
            w.kurtosis > 2.0 && (w.skewness < -0.35 || w.rawDynamicPeakSigned < 0.0) ->
                "Pothole / Depression (Heuristic)"
            w.kurtosis > 1.5 && (w.skewness > 0.35 || w.rawDynamicPeakSigned > 0.0) ->
                "Bump / Speed Breaker (Heuristic)"
            w.rms > 0.15 && w.kurtosis <= 1.5 ->
                "Rough Road (Heuristic)"
            else ->
                "Unusual Vibration (Heuristic)"
        }
    }
}
