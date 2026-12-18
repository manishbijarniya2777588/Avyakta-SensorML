package com.avyakta.sensorml.ml

import com.avyakta.sensorml.data.model.AnomalyEvent
import com.avyakta.sensorml.data.model.SensorReading
import kotlin.math.roundToInt

/**
 * Explicitly separates Statistical Anomaly Scores from Experimental Road Quality Index.
 * Note: RoadQualityRating is NOT a physical IRI / ISO-8608 laser-profilometer measurement
 * until field-calibrated with ground-truth pavement reference instruments.
 */
data class RoadQualityRating(
    val scoreOutOf100: Int,
    val grade: String,          // A, B, C, D, F
    val conditionLabel: String, // Smooth, Fair, Moderate, Poor, Severe (Heuristic)
    val anomalyRatePct: Double,
    val meanIForestScore: Double,
    val meanConsensusScore: Double,
    val peakAccelG: Double,
    val isPhysicalIriCalibrated: Boolean = false,
    val disclaimer: String = "Experimental heuristic estimate from vibration density (not IRI/ISO-8608 calibrated)"
)

data class ModelBenchmarkRating(
    val datasetName: String,
    val totalLabeledWindows: Int,
    val truePositives: Int,
    val falsePositives: Int,
    val falseNegatives: Int,
    val trueNegatives: Int,
    val precision: Double,
    val recall: Double,
    val f1Score: Double,
    val specificity: Double,
    val modelGrade: String,
    val roadQuality: RoadQualityRating,
    val breakdownByTag: Map<String, Pair<Int, Int>> // tag -> (detected, total)
)

object RoadRatingEngine {

    fun computeRoadQuality(events: List<AnomalyEvent>): RoadQualityRating {
        if (events.isEmpty()) {
            return RoadQualityRating(100, "A", "No Data", 0.0, 0.0, 0.0, 0.0)
        }
        val flagged = events.count { it.isAnomaly }
        val anomalyRate = flagged.toDouble() / events.size.toDouble()
        val meanIf = events.sumOf { it.iforestScore } / events.size.toDouble()
        val meanCons = events.sumOf {
            if (it.consensusScore > 0.0) it.consensusScore else it.iforestScore
        } / events.size.toDouble()
        val peakG = events.maxOf { it.peakAccel }
        val criticalCount = events.count { it.isAnomaly && it.severity == "CRITICAL" }

        val densityPenalty = anomalyRate * 110.0
        val scorePenalty = ((meanIf - 0.45).coerceAtLeast(0.0)) * 90.0
        val criticalPenalty = (criticalCount.toDouble() / events.size.toDouble()) * 45.0

        val rawScore = (100.0 - densityPenalty - scorePenalty - criticalPenalty).roundToInt().coerceIn(5, 100)
        val (grade, label) = when {
            rawScore >= 88 -> "A" to "Smooth Road (Est.)"
            rawScore >= 74 -> "B" to "Fair Surface (Est.)"
            rawScore >= 58 -> "C" to "Moderate Roughness (Est.)"
            rawScore >= 40 -> "D" to "Poor / Deteriorated (Est.)"
            else -> "F" to "Severe Hazards (Est.)"
        }

        return RoadQualityRating(
            scoreOutOf100 = rawScore,
            grade = grade,
            conditionLabel = label,
            anomalyRatePct = anomalyRate * 100.0,
            meanIForestScore = meanIf,
            meanConsensusScore = meanCons,
            peakAccelG = peakG
        )
    }

    /**
     * Evaluates either global pretrained Isolation Forest OR calibrated Consensus events
     * ONLY when verified ground-truth labels exist on readings.
     */
    fun benchmarkLabeledDataset(
        datasetName: String,
        readings: List<SensorReading>,
        forest: IsolationForest,
        windowSize: Int = 40,
        stepSize: Int = 20,
        threshold: Double = 0.55
    ): ModelBenchmarkRating {
        val labeled = readings.filter { it.label.isNotBlank() }
        require(labeled.size >= windowSize) { "Need labeled time-series readings to compute benchmark rating." }

        val schema = FeatureSchema.fromVersion(forest.schemaVersion)
        val windows = FeatureExtractor.extractWindows(labeled, windowSize, stepSize)
        val byId = labeled.associateBy { it.id }

        var tp = 0; var fp = 0; var fn = 0; var tn = 0
        val tagStats = mutableMapOf<String, Pair<Int, Int>>()
        val events = mutableListOf<AnomalyEvent>()

        for (w in windows) {
            val labelsInWindow = w.readingIds.mapNotNull { byId[it]?.label?.trim() }.filter { it.isNotEmpty() }
            val anomalyLabels = labelsInWindow.filter { !it.equals("Normal", ignoreCase = true) }
            val actualIsAnomaly = anomalyLabels.size >= 2
            val dominantTag = if (actualIsAnomaly) {
                anomalyLabels.groupingBy { it }.eachCount().maxByOrNull { it.value }?.key ?: "Anomaly"
            } else {
                "Normal"
            }

            val score = forest.score(w.toFeatureVector(schema))
            val predIsAnomaly = score >= threshold

            when {
                actualIsAnomaly && predIsAnomaly -> tp++
                !actualIsAnomaly && predIsAnomaly -> fp++
                actualIsAnomaly && !predIsAnomaly -> fn++
                else -> tn++
            }

            val prev = tagStats[dominantTag] ?: (0 to 0)
            tagStats[dominantTag] = (prev.first + if (predIsAnomaly) 1 else 0) to (prev.second + 1)

            events.add(
                AnomalyEvent(
                    sessionId = w.sessionId,
                    modelId = "benchmark",
                    windowStartMs = w.startMs,
                    windowEndMs = w.endMs,
                    sampleCount = w.sampleCount,
                    iforestScore = score,
                    consensusScore = score,
                    isAnomaly = predIsAnomaly,
                    severity = if (score >= threshold + 0.12) "HIGH" else if (predIsAnomaly) "MEDIUM" else "LOW",
                    heuristicType = if (predIsAnomaly) "$dominantTag (Detected)" else "Normal",
                    rms = w.rms,
                    peakAccel = w.peakAccel
                )
            )
        }

        val precision = if (tp + fp > 0) tp.toDouble() / (tp + fp) else 0.0
        val recall = if (tp + fn > 0) tp.toDouble() / (tp + fn) else 0.0
        val f1 = if (precision + recall > 0.0) 2.0 * precision * recall / (precision + recall) else 0.0
        val specificity = if (tn + fp > 0) tn.toDouble() / (tn + fp) else 0.0

        val grade = when {
            f1 >= 0.75 -> "A (Strong)"
            f1 >= 0.60 -> "B (Good)"
            f1 >= 0.45 -> "C (Fair)"
            else -> "D (Low-Recall / Conservative)"
        }

        return ModelBenchmarkRating(
            datasetName = datasetName,
            totalLabeledWindows = windows.size,
            truePositives = tp,
            falsePositives = fp,
            falseNegatives = fn,
            trueNegatives = tn,
            precision = precision,
            recall = recall,
            f1Score = f1,
            specificity = specificity,
            modelGrade = grade,
            roadQuality = computeRoadQuality(events),
            breakdownByTag = tagStats
        )
    }
}
