package com.avyakta.sensorml.ml

import com.avyakta.sensorml.data.model.AnomalyEvent
import com.avyakta.sensorml.data.model.SensorReading
import com.avyakta.sensorml.data.model.TrainedModelMetadata
import java.io.File
import kotlin.math.abs

enum class ConsensusMode(val label: String) {
    IF_ALONE("IF Only"),
    LOF_ALONE("LOF Only"),
    IF_AND_LOF("IF AND LOF"),
    IF_OR_LOF("IF OR LOF"),
    CALIBRATED_WEIGHTED("Calibrated IF+LOF")
}

class EmpiricalScoreCalibrator(private val gridSize: Int = 101) {
    private var refValues: DoubleArray = DoubleArray(gridSize)

    fun fit(rawScores: DoubleArray): EmpiricalScoreCalibrator {
        if (rawScores.isEmpty()) return this
        val sorted = rawScores.sortedArray()
        refValues = DoubleArray(gridSize) { idx ->
            val q = idx.toDouble() / (gridSize - 1).toDouble()
            val pos = q * (sorted.size - 1)
            val lo = pos.toInt().coerceIn(0, sorted.lastIndex)
            val hi = (lo + 1).coerceIn(0, sorted.lastIndex)
            val frac = pos - lo
            sorted[lo] * (1.0 - frac) + sorted[hi] * frac
        }
        return this
    }

    fun transform(score: Double): Double {
        if (refValues.isEmpty()) return score.coerceIn(0.0, 1.0)
        if (score <= refValues.first()) return 0.0
        if (score >= refValues.last()) return 1.0
        for (i in 0 until refValues.lastIndex) {
            if (score <= refValues[i + 1]) {
                val span = refValues[i + 1] - refValues[i]
                val frac = if (span > 1e-12) (score - refValues[i]) / span else 0.0
                return ((i + frac) / (gridSize - 1).toDouble()).coerceIn(0.0, 1.0)
            }
        }
        return 1.0
    }
}

data class AnomalyDetectionRunResult(
    val modelMetadata: TrainedModelMetadata,
    val events: List<AnomalyEvent>,
    val forest: IsolationForest,
    val readingScores: Map<Long, Double>,
    val processingLatencyMs: Long = 0L,
    val schemaVersion: String = FeatureSchema.V1_10D.versionId
)

/**
 * End-to-end Unsupervised Road Anomaly Detection Pipeline:
 * 1. Filters out manual-only isolated observations
 * 2. Segments continuous streams into sliding windows (default 40 samples = 2.0s @ 20 Hz)
 * 3. Extracts versioned statistical + 3D gravity-orientation features
 * 4. Runs Isolation Forest (T=300, psi=256) + Bounded LOF (k=30, B=2000)
 * 5. Calibrates both detectors via ECDF quantiles, applies Consensus + One-Sided Energy Gate
 */
class RoadAnomalyPipeline {

    fun trainAndDetect(
        readings: List<SensorReading>,
        sessionScope: String,
        modelDir: File,
        nTrees: Int = 300,
        windowSize: Int = 40,
        stepSize: Int = 20,
        threshold: Double = 0.72,
        computeLof: Boolean = true,
        schema: FeatureSchema = FeatureSchema.V1_10D,
        consensusMode: ConsensusMode = ConsensusMode.CALIBRATED_WEIGHTED,
        wIf: Double = 0.80,
        trimTopFraction: Double = 0.10,
        applyEnergyGate: Boolean = true,
        randomSeed: Int? = 42
    ): AnomalyDetectionRunResult {
        val t0 = System.nanoTime()
        val streamReadings = readings.filter { it.source != "manual" }
        require(streamReadings.size >= 16) {
            "Need at least 16 time-series sensor or imported readings (manual entries alone are insufficient for time-window ML training)."
        }

        val windows = FeatureExtractor.extractWindows(streamReadings, windowSize, stepSize)
        require(windows.size >= 4) {
            "Insufficient segmented windows (${windows.size}). Record or import more continuous data."
        }

        // Contamination-resistant baseline subset: trim top violent bursts when enough windows exist
        val trainWindows = if (trimTopFraction > 0.0 && windows.size >= 30) {
            val sortedRms = windows.map { it.rms }.sorted()
            val cutIdx = ((1.0 - trimTopFraction) * sortedRms.size).toInt().coerceIn(4, sortedRms.lastIndex)
            val rmsCap = sortedRms[cutIdx]
            windows.filter { it.rms <= rmsCap }.ifEmpty { windows }
        } else {
            windows
        }

        val trainVectors = trainWindows.map { it.toFeatureVector(schema) }
        val forest = IsolationForest(
            nTrees = nTrees,
            subSampleSize = minOf(256, trainVectors.size),
            randomSeed = randomSeed,
            schemaVersion = schema.versionId,
            featureNames = WindowFeatures.featureNamesFor(schema),
            datasetVersion = sessionScope
        )
        forest.fit(trainVectors)

        val modelId = "iforest_${schema.versionId}_${System.currentTimeMillis()}"
        if (!modelDir.exists()) modelDir.mkdirs()
        val modelFile = File(modelDir, "$modelId.json")
        modelFile.writeText(forest.toJson())

        return scoreWithModel(
            forest = forest,
            modelId = modelId,
            modelFilePath = modelFile.absolutePath,
            trainBaselineWindows = trainWindows,
            evalWindows = windows,
            sessionScope = sessionScope,
            windowSize = windowSize,
            stepSize = stepSize,
            totalObs = streamReadings.size,
            threshold = threshold,
            computeLof = computeLof,
            schema = schema,
            consensusMode = consensusMode,
            wIf = wIf,
            applyEnergyGate = applyEnergyGate,
            adaptationMode = "SESSION_ADAPTIVE_CONSENSUS",
            startTimeNs = t0
        )
    }

    /**
     * Phase 7 Mode B/C: Trains strictly on the initial unlabeled adaptation prefix (e.g. first 60s-300s),
     * freezes both Isolation Forest & Bounded LOF reference, and scores the rest of the stream.
     */
    fun trainAdaptivePrefixAndScoreTail(
        readings: List<SensorReading>,
        sessionScope: String,
        modelDir: File,
        adaptationFraction: Double = 0.25,
        nTrees: Int = 300,
        windowSize: Int = 40,
        stepSize: Int = 20,
        threshold: Double = 0.72,
        schema: FeatureSchema = FeatureSchema.V1_10D,
        randomSeed: Int = 42
    ): AnomalyDetectionRunResult {
        val t0 = System.nanoTime()
        val streamReadings = readings.filter { it.source != "manual" }
        val windows = FeatureExtractor.extractWindows(streamReadings, windowSize, stepSize)
        require(windows.size >= 16) { "Need at least 16 windows for session-adaptive training." }

        val prefixCount = (windows.size * adaptationFraction).toInt().coerceIn(8, windows.size - 4)
        val prefixWindows = windows.subList(0, prefixCount)
        val tailWindows = windows.subList(prefixCount, windows.size)

        val sortedRms = prefixWindows.map { it.rms }.sorted()
        val rmsCap = sortedRms[((0.90) * sortedRms.size).toInt().coerceIn(4, sortedRms.lastIndex)]
        val cleanPrefix = prefixWindows.filter { it.rms <= rmsCap }.ifEmpty { prefixWindows }

        val forest = IsolationForest(
            nTrees = nTrees,
            subSampleSize = minOf(256, cleanPrefix.size),
            randomSeed = randomSeed,
            schemaVersion = schema.versionId,
            featureNames = WindowFeatures.featureNamesFor(schema),
            datasetVersion = sessionScope
        ).apply { fit(cleanPrefix.map { it.toFeatureVector(schema) }) }

        val modelId = "adaptive_${schema.versionId}_${System.currentTimeMillis()}"
        if (!modelDir.exists()) modelDir.mkdirs()
        val modelFile = File(modelDir, "$modelId.json")
        modelFile.writeText(forest.toJson())

        return scoreWithModel(
            forest = forest,
            modelId = modelId,
            modelFilePath = modelFile.absolutePath,
            trainBaselineWindows = cleanPrefix,
            evalWindows = tailWindows,
            sessionScope = sessionScope,
            windowSize = windowSize,
            stepSize = stepSize,
            totalObs = streamReadings.size,
            threshold = threshold,
            computeLof = true,
            schema = schema,
            consensusMode = ConsensusMode.CALIBRATED_WEIGHTED,
            wIf = 0.80,
            applyEnergyGate = true,
            adaptationMode = "PREFIX_ADAPTIVE_FROZEN",
            startTimeNs = t0
        )
    }

    fun scoreWithExistingModel(
        forest: IsolationForest,
        modelMetadata: TrainedModelMetadata,
        readings: List<SensorReading>,
        sessionScope: String,
        threshold: Double = modelMetadata.anomalyThreshold,
        computeLof: Boolean = true,
        consensusMode: ConsensusMode = ConsensusMode.CALIBRATED_WEIGHTED,
        wIf: Double = 0.80,
        applyEnergyGate: Boolean = true
    ): AnomalyDetectionRunResult {
        val t0 = System.nanoTime()
        val streamReadings = readings.filter { it.source != "manual" }
        require(streamReadings.size >= 4) { "Need at least 4 continuous sensor readings to score." }
        val schema = FeatureSchema.fromVersion(forest.schemaVersion)
        require(forest.isCompatibleWith(schema.dims, schema.versionId)) {
            "Saved model schema '${forest.schemaVersion}' is incompatible with expected feature dims ${schema.dims}."
        }

        val windows = FeatureExtractor.extractWindows(
            streamReadings,
            modelMetadata.windowSizeSamples.coerceAtLeast(10),
            modelMetadata.stepSizeSamples.coerceAtLeast(5)
        )
        require(windows.isNotEmpty()) { "Could not segment readings into feature windows." }

        return scoreWithModel(
            forest = forest,
            modelId = modelMetadata.modelId,
            modelFilePath = modelMetadata.modelFilePath,
            trainBaselineWindows = windows,
            evalWindows = windows,
            sessionScope = sessionScope,
            windowSize = modelMetadata.windowSizeSamples,
            stepSize = modelMetadata.stepSizeSamples,
            totalObs = streamReadings.size,
            threshold = threshold,
            computeLof = computeLof,
            schema = schema,
            consensusMode = consensusMode,
            wIf = wIf,
            applyEnergyGate = applyEnergyGate,
            adaptationMode = modelMetadata.adaptationMode,
            startTimeNs = t0
        )
    }

    private fun scoreWithModel(
        forest: IsolationForest,
        modelId: String,
        modelFilePath: String,
        trainBaselineWindows: List<WindowFeatures>,
        evalWindows: List<WindowFeatures>,
        sessionScope: String,
        windowSize: Int,
        stepSize: Int,
        totalObs: Int,
        threshold: Double,
        computeLof: Boolean,
        schema: FeatureSchema,
        consensusMode: ConsensusMode,
        wIf: Double,
        applyEnergyGate: Boolean,
        adaptationMode: String,
        startTimeNs: Long
    ): AnomalyDetectionRunResult {
        val baseVectors = trainBaselineWindows.map { it.toFeatureVector(schema) }
        val baseStd = baseVectors.map { forest.standardize(it) }
        val evalVectors = evalWindows.map { it.toFeatureVector(schema) }
        val evalStd = evalVectors.map { forest.standardize(it) }

        val baseIfRaw = DoubleArray(baseVectors.size) { forest.score(baseVectors[it]) }
        val evalIfRaw = DoubleArray(evalVectors.size) { forest.score(evalVectors[it]) }

        val baseLofRaw: DoubleArray
        val evalLofRaw: DoubleArray
        if (computeLof && baseStd.size >= 4) {
            val lof = LocalOutlierFactor(kNeighbors = 30, maxRefPoints = 2000)
            lof.fitReference(baseStd)
            baseLofRaw = lof.scoreBatch(baseStd)
            evalLofRaw = lof.scoreBatch(evalStd)
        } else {
            baseLofRaw = DoubleArray(baseVectors.size) { 1.0 }
            evalLofRaw = DoubleArray(evalVectors.size) { 1.0 }
        }

        // Empirical Quantile Calibration (fit strictly on baseline reference, never labels)
        val calIf = EmpiricalScoreCalibrator().fit(baseIfRaw)
        val calLof = EmpiricalScoreCalibrator().fit(baseLofRaw)

        // Baseline median RMS for physical 1-sided energy gate
        val baseRmsSorted = trainBaselineWindows.map { it.rms }.sorted()
        val baselineMedRms = baseRmsSorted[baseRmsSorted.size / 2]

        val readingMaxScore = mutableMapOf<Long, Double>()
        val events = mutableListOf<AnomalyEvent>()

        var scoreSum = 0.0
        var maxScore = 0.0
        var anomalyCount = 0

        evalWindows.forEachIndexed { idx, w ->
            val rawIf = evalIfRaw[idx]
            val rawLof = evalLofRaw[idx]
            val pIf = calIf.transform(rawIf)
            val pLof = calLof.transform(rawLof)

            var finalScore = when (consensusMode) {
                ConsensusMode.IF_ALONE -> pIf
                ConsensusMode.LOF_ALONE -> pLof
                ConsensusMode.IF_AND_LOF -> minOf(pIf, pLof)
                ConsensusMode.IF_OR_LOF -> maxOf(pIf, pLof)
                ConsensusMode.CALIBRATED_WEIGHTED -> wIf * pIf + (1.0 - wIf) * pLof
            }

            if (applyEnergyGate && baselineMedRms > 1e-6 && w.rms < 0.85 * baselineMedRms) {
                finalScore *= 0.1
            }

            val isAnomaly = finalScore >= threshold
            scoreSum += finalScore
            if (finalScore > maxScore) maxScore = finalScore
            if (isAnomaly) anomalyCount++

            for (rid in w.readingIds) {
                val prev = readingMaxScore[rid] ?: -1.0
                if (finalScore > prev) readingMaxScore[rid] = finalScore
            }

            val zVec = evalStd[idx]
            val contributing = buildContributingFeatures(zVec, schema)
            val severity = classifySeverity(finalScore, threshold)
            val heuristic = if (isAnomaly) interpretHeuristicType(w) else "Normal Surface"

            events.add(
                AnomalyEvent(
                    sessionId = w.sessionId,
                    modelId = modelId,
                    windowStartMs = w.startMs,
                    windowEndMs = w.endMs,
                    sampleCount = w.sampleCount,
                    iforestScore = rawIf,
                    lofScore = rawLof,
                    consensusScore = finalScore,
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

        val latencyMs = (System.nanoTime() - startTimeNs) / 1_000_000L
        val meta = TrainedModelMetadata(
            modelId = modelId,
            trainingSessionScope = sessionScope,
            schemaVersion = schema.versionId,
            datasetVersion = forest.datasetVersion,
            adaptationMode = adaptationMode,
            nTrees = forest.nTrees,
            subSampleSize = forest.trainingSampleSize,
            windowSizeSamples = windowSize,
            stepSizeSamples = stepSize,
            totalWindowsTrained = trainBaselineWindows.size,
            totalObservationsUsed = totalObs,
            anomalyThreshold = threshold,
            meanScore = scoreSum / evalWindows.size.toDouble(),
            maxScore = maxScore,
            anomaliesFlagged = anomalyCount,
            modelFilePath = modelFilePath,
            featureNames = WindowFeatures.featureNamesFor(schema).joinToString(",")
        )

        return AnomalyDetectionRunResult(
            modelMetadata = meta,
            events = events.sortedByDescending { it.consensusScore },
            forest = forest,
            readingScores = readingMaxScore,
            processingLatencyMs = latencyMs,
            schemaVersion = schema.versionId
        )
    }

    private fun buildContributingFeatures(zVec: DoubleArray, schema: FeatureSchema): String {
        val names = WindowFeatures.featureNamesFor(schema)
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
            score >= maxOf(0.92, threshold + 0.14) -> "CRITICAL"
            score >= maxOf(0.82, threshold + 0.06) -> "HIGH"
            score >= threshold -> "MEDIUM"
            else -> "LOW"
        }
    }

    private fun interpretHeuristicType(w: WindowFeatures): String {
        return when {
            w.kurtosis > 2.0 && (w.skewness < -0.35 || w.rawDynamicPeakSigned < 0.0) ->
                "Pothole / Depression (Heuristic)"
            w.kurtosis > 1.5 && (w.skewness > 0.35 || w.rawDynamicPeakSigned > 0.0) ->
                "Bump / Speed Breaker (Heuristic)"
            w.rms > 0.12 && w.kurtosis <= 1.5 ->
                "Rough Road (Heuristic)"
            else ->
                "Unusual Vibration (Heuristic)"
        }
    }
}
