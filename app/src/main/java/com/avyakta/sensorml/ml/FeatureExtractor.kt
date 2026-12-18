package com.avyakta.sensorml.ml

import com.avyakta.sensorml.data.model.SensorReading
import kotlin.math.abs
import kotlin.math.pow
import kotlin.math.sqrt

data class WindowFeatures(
    val sessionId: String,
    val windowIndex: Int,
    val startMs: Long,
    val endMs: Long,
    val readingIds: List<Long>,
    val sampleCount: Int,
    val rms: Double,
    val stdDev: Double,
    val variance: Double,
    val peakAccel: Double,
    val peakToPeak: Double,
    val signalEnergy: Double,
    val skewness: Double,
    val kurtosis: Double,
    val gyroRms: Double,
    val meanSpeed: Double,
    val meanLat: Double,
    val meanLon: Double,
    val rawDynamicPeakSigned: Double // Positive for upward bump tendency, negative for downward drop
) {
    fun toFeatureVector(): DoubleArray = doubleArrayOf(
        rms,
        stdDev,
        variance,
        peakAccel,
        peakToPeak,
        signalEnergy,
        skewness,
        kurtosis,
        gyroRms,
        meanSpeed
    )

    companion object {
        val FEATURE_NAMES = listOf(
            "RMS",
            "Std Dev",
            "Variance",
            "Peak Accel",
            "Peak-to-Peak",
            "Signal Energy",
            "Skewness",
            "Kurtosis",
            "Gyro RMS",
            "Mean Speed"
        )
    }
}

object FeatureExtractor {

    /**
     * Segments readings per session into overlapping sliding windows and extracts
     * time-domain statistical features from preprocessed acceleration & gyroscope signals.
     */
    fun extractWindows(
        readings: List<SensorReading>,
        windowSize: Int = 20,
        stepSize: Int = 10
    ): List<WindowFeatures> {
        if (readings.isEmpty()) return emptyList()
        val effectiveWin = windowSize.coerceAtLeast(4)
        val effectiveStep = stepSize.coerceAtLeast(1)

        val windows = mutableListOf<WindowFeatures>()
        val bySession = readings.groupBy { it.sessionId }

        for ((sessionId, sessionReadings) in bySession) {
            val sorted = sessionReadings.sortedBy {
                if (it.elapsedRealtimeNanos > 0L) it.elapsedRealtimeNanos else it.timestamp
            }
            if (sorted.size < 4) continue

            // If session is smaller than effectiveWin, evaluate as one window when >= 4 samples
            if (sorted.size < effectiveWin) {
                windows.add(computeWindow(sessionId, 0, sorted))
                continue
            }

            var idx = 0
            var winIdx = 0
            while (idx + effectiveWin <= sorted.size) {
                val slice = sorted.subList(idx, idx + effectiveWin)
                windows.add(computeWindow(sessionId, winIdx++, slice))
                idx += effectiveStep
            }
            // Tail window if missed significant tail
            if (idx < sorted.size && sorted.size - idx >= effectiveWin / 2) {
                val slice = sorted.subList(sorted.size - effectiveWin, sorted.size)
                windows.add(computeWindow(sessionId, winIdx, slice))
            }
        }
        return windows
    }

    fun computeWindow(
        sessionId: String,
        winIdx: Int,
        slice: List<SensorReading>
    ): WindowFeatures {
        val n = slice.size.toDouble()

        // Prefer linear acceleration if captured, else use accel magnitude centered around window mean (gravity removal)
        val hasLinear = slice.any { it.lax != 0.0 || it.lay != 0.0 || it.laz != 0.0 }

        val rawMag = DoubleArray(slice.size) { i ->
            val r = slice[i]
            if (hasLinear) {
                sqrt(r.lax * r.lax + r.lay * r.lay + r.laz * r.laz)
            } else {
                sqrt(r.ax * r.ax + r.ay * r.ay + r.az * r.az)
            }
        }

        val meanMag = rawMag.sum() / n

        // Centered dynamic signal (removes DC gravity offset when raw accelerometer is used)
        val dynSignal = DoubleArray(slice.size) { i ->
            if (hasLinear) rawMag[i] else (rawMag[i] - meanMag)
        }

        val dynMean = dynSignal.sum() / n
        val rms = sqrt(dynSignal.sumOf { it * it } / n)
        val variance = dynSignal.sumOf { (it - dynMean).pow(2) } / n
        val stdDev = sqrt(variance)
        val peakAccel = dynSignal.maxOf { abs(it) }
        val minDyn = dynSignal.min()
        val maxDyn = dynSignal.max()
        val peakToPeak = maxDyn - minDyn
        val signalEnergy = dynSignal.sumOf { it * it } / n

        // Signed peak (helps distinguish bump vs pothole heuristically)
        val signedPeak = if (abs(maxDyn) >= abs(minDyn)) maxDyn else minDyn

        // Skewness and Excess Kurtosis
        val (skewness, kurtosis) = if (stdDev > 1e-9) {
            var m3 = 0.0
            var m4 = 0.0
            for (v in dynSignal) {
                val z = (v - dynMean) / stdDev
                m3 += z * z * z
                m4 += z * z * z * z
            }
            (m3 / n) to ((m4 / n) - 3.0)
        } else {
            0.0 to 0.0
        }

        val gyroRms = sqrt(slice.sumOf { it.gx * it.gx + it.gy * it.gy + it.gz * it.gz } / n)
        val meanSpeed = slice.sumOf { it.speed } / n

        val gpsPoints = slice.filter { it.latitude != 0.0 || it.longitude != 0.0 }
        val meanLat = if (gpsPoints.isNotEmpty()) gpsPoints.sumOf { it.latitude } / gpsPoints.size else 0.0
        val meanLon = if (gpsPoints.isNotEmpty()) gpsPoints.sumOf { it.longitude } / gpsPoints.size else 0.0

        return WindowFeatures(
            sessionId = sessionId,
            windowIndex = winIdx,
            startMs = slice.first().timestamp,
            endMs = slice.last().timestamp,
            readingIds = slice.map { it.id },
            sampleCount = slice.size,
            rms = rms,
            stdDev = stdDev,
            variance = variance,
            peakAccel = peakAccel,
            peakToPeak = peakToPeak,
            signalEnergy = signalEnergy,
            skewness = skewness,
            kurtosis = kurtosis,
            gyroRms = gyroRms,
            meanSpeed = meanSpeed,
            meanLat = meanLat,
            meanLon = meanLon,
            rawDynamicPeakSigned = signedPeak
        )
    }
}
