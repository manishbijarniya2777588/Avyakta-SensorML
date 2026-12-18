package com.avyakta.sensorml.ml

import com.avyakta.sensorml.data.model.SensorReading
import kotlin.math.abs
import kotlin.math.pow
import kotlin.math.sqrt

enum class FeatureSchema(val versionId: String, val dims: Int) {
    V1_10D("v1_10d", 10),
    V3_ORIENT_14D("v3_orient_14d", 14);

    companion object {
        fun fromVersion(id: String?): FeatureSchema =
            entries.firstOrNull { it.versionId == id } ?: V1_10D
    }
}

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
    val rawDynamicPeakSigned: Double,
    val meanLat: Double = 0.0,
    val meanLon: Double = 0.0,
    // V3 orientation-normalized 3D gravity-axis projection features
    val vertRms: Double = rms,
    val horizRms: Double = 0.0,
    val vertPeak: Double = peakAccel,
    val gyroPeak: Double = gyroRms
) {
    fun toFeatureVector(schema: FeatureSchema = FeatureSchema.V1_10D): DoubleArray = when (schema) {
        FeatureSchema.V1_10D -> doubleArrayOf(
            rms, stdDev, variance, peakAccel, peakToPeak,
            signalEnergy, skewness, kurtosis, gyroRms, meanSpeed
        )
        FeatureSchema.V3_ORIENT_14D -> doubleArrayOf(
            rms, stdDev, variance, peakAccel, peakToPeak,
            signalEnergy, skewness, kurtosis, gyroRms, meanSpeed,
            vertRms, horizRms, vertPeak, gyroPeak
        )
    }

    companion object {
        val FEATURE_NAMES = listOf(
            "RMS", "Std Dev", "Variance", "Peak Accel", "Peak-to-Peak",
            "Signal Energy", "Skewness", "Kurtosis", "Gyro RMS", "Mean Speed"
        )

        val FEATURE_NAMES_V3 = FEATURE_NAMES + listOf(
            "Vert RMS", "Horiz RMS", "Vert Peak", "Gyro Peak"
        )

        fun featureNamesFor(schema: FeatureSchema): List<String> = when (schema) {
            FeatureSchema.V1_10D -> FEATURE_NAMES
            FeatureSchema.V3_ORIENT_14D -> FEATURE_NAMES_V3
        }
    }
}

object FeatureExtractor {

    /**
     * Segments readings per session into overlapping sliding windows and extracts
     * consistent centered statistical + 3D gravity-projected orientation features.
     * Fixes Phase-1 algebraic mismatch by centering dynamic magnitude on both ACC and LACC.
     */
    fun extractWindows(
        readings: List<SensorReading>,
        windowSize: Int = 40,
        stepSize: Int = 20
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
        val hasLinear = slice.any { it.lax != 0.0 || it.lay != 0.0 || it.laz != 0.0 }

        val rawMag = DoubleArray(slice.size) { i ->
            val r = slice[i]
            if (hasLinear) sqrt(r.lax * r.lax + r.lay * r.lay + r.laz * r.laz)
            else sqrt(r.ax * r.ax + r.ay * r.ay + r.az * r.az)
        }
        val meanMag = rawMag.sum() / n

        // Consistent zero-mean centering for both ACC and LACC prevents distribution mismatch
        val dynSignal = DoubleArray(slice.size) { i -> rawMag[i] - meanMag }
        val dynMean = dynSignal.sum() / n
        val rms = sqrt(dynSignal.sumOf { it * it } / n)
        val variance = dynSignal.sumOf { (it - dynMean).pow(2) } / n
        val stdDev = sqrt(variance)
        val peakAccel = dynSignal.maxOf { abs(it) }
        val minDyn = dynSignal.min()
        val maxDyn = dynSignal.max()
        val peakToPeak = maxDyn - minDyn
        val signalEnergy = dynSignal.sumOf { it * it } / n
        val signedPeak = if (abs(maxDyn) >= abs(minDyn)) maxDyn else minDyn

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

        // 3D Gravity-Axis Projection (Orientation-independent vertical vs horizontal decomposition)
        var gxMean = 0.0; var gyMean = 0.0; var gzMean = 0.0
        for (r in slice) {
            gxMean += if (hasLinear) r.lax else r.ax
            gyMean += if (hasLinear) r.lay else r.ay
            gzMean += if (hasLinear) r.laz else r.az
        }
        gxMean /= n; gyMean /= n; gzMean /= n
        val gNorm = sqrt(gxMean * gxMean + gyMean * gyMean + gzMean * gzMean)

        var vertRms = rms
        var horizRms = 0.0
        var vertPeak = peakAccel
        if (gNorm > 0.1) {
            val ux = gxMean / gNorm; val uy = gyMean / gNorm; val uz = gzMean / gNorm
            var vSqSum = 0.0; var hSqSum = 0.0; var vPk = 0.0
            for (r in slice) {
                val dx = (if (hasLinear) r.lax else r.ax) - gxMean
                val dy = (if (hasLinear) r.lay else r.ay) - gyMean
                val dz = (if (hasLinear) r.laz else r.az) - gzMean
                val proj = dx * ux + dy * uy + dz * uz
                val hx = dx - proj * ux; val hy = dy - proj * uy; val hz = dz - proj * uz
                vSqSum += proj * proj
                hSqSum += hx * hx + hy * hy + hz * hz
                val ap = abs(proj)
                if (ap > vPk) vPk = ap
            }
            vertRms = sqrt(vSqSum / n)
            horizRms = sqrt(hSqSum / n)
            vertPeak = vPk
        }

        val gyroSq = slice.map { it.gx * it.gx + it.gy * it.gy + it.gz * it.gz }
        val gyroRms = sqrt(gyroSq.sum() / n)
        val gyroPeak = sqrt(gyroSq.max())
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
            rawDynamicPeakSigned = signedPeak,
            meanLat = meanLat,
            meanLon = meanLon,
            vertRms = vertRms,
            horizRms = horizRms,
            vertPeak = vertPeak,
            gyroPeak = gyroPeak
        )
    }
}