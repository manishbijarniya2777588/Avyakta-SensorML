package com.avyakta.sensorml.ml

import kotlin.math.max
import kotlin.math.sqrt

/**
 * Genuine Local Outlier Factor (Breunig et al., 2000) for density-based anomaly comparison
 * alongside Isolation Forest.
 */
class LocalOutlierFactor(private val kNeighbors: Int = 10) {

    fun computeScores(standardizedData: List<DoubleArray>): DoubleArray {
        val n = standardizedData.size
        if (n <= 2) return DoubleArray(n) { 1.0 }
        val k = minOf(kNeighbors, n - 1).coerceAtLeast(2)

        // Pairwise Euclidean distances (capped for reasonable on-device windows, up to ~2000 windows)
        val distMatrix = Array(n) { DoubleArray(n) }
        for (i in 0 until n) {
            for (j in i + 1 until n) {
                val d = euclidean(standardizedData[i], standardizedData[j])
                distMatrix[i][j] = d
                distMatrix[j][i] = d
            }
        }

        // Find k-nearest neighbors & k-distance for each point
        val kDistances = DoubleArray(n)
        val neighbors = Array(n) { IntArray(k) }

        for (i in 0 until n) {
            val sortedOthers = (0 until n)
                .filter { it != i }
                .sortedBy { distMatrix[i][it] }
                .take(k)
            neighbors[i] = sortedOthers.toIntArray()
            kDistances[i] = distMatrix[i][sortedOthers.last()]
        }

        // Local Reachability Density (LRD)
        val lrd = DoubleArray(n)
        for (i in 0 until n) {
            var reachSum = 0.0
            for (o in neighbors[i]) {
                reachSum += max(kDistances[o], distMatrix[i][o])
            }
            lrd[i] = if (reachSum < 1e-12) 1e6 else k.toDouble() / reachSum
        }

        // LOF(p) = mean(LRD(o) / LRD(p))
        return DoubleArray(n) { i ->
            val ratioSum = neighbors[i].sumOf { o -> lrd[o] / lrd[i] }
            (ratioSum / k.toDouble()).coerceIn(0.0, 20.0)
        }
    }

    private fun euclidean(a: DoubleArray, b: DoubleArray): Double {
        var sum = 0.0
        for (i in a.indices) {
            val diff = a[i] - b[i]
            sum += diff * diff
        }
        return sqrt(sum)
    }
}
