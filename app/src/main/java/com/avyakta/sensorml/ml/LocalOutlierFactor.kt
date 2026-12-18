package com.avyakta.sensorml.ml

import kotlin.math.max
import kotlin.math.sqrt

/**
 * Bounded-Memory Local Outlier Factor (Breunig et al., 2000).
 * Uses a bounded reference buffer (default maxRefPoints = 2000) so query evaluation
 * runs in O(N * B) with O(B) memory instead of allocating an O(N^2) matrix.
 */
class LocalOutlierFactor(
    private val kNeighbors: Int = 30,
    private val maxRefPoints: Int = 2000
) {
    private var refPoints: List<DoubleArray> = emptyList()
    private var refKDist: DoubleArray = DoubleArray(0)
    private var refLrd: DoubleArray = DoubleArray(0)
    private var effectiveK: Int = 2

    fun fitReference(standardizedRef: List<DoubleArray>) {
        if (standardizedRef.size <= 2) {
            refPoints = standardizedRef
            return
        }
        val sampled = if (standardizedRef.size > maxRefPoints) {
            val step = standardizedRef.size.toDouble() / maxRefPoints.toDouble()
            List(maxRefPoints) { i -> standardizedRef[(i * step).toInt().coerceIn(0, standardizedRef.lastIndex)] }
        } else {
            standardizedRef
        }
        val b = sampled.size
        effectiveK = minOf(kNeighbors, b - 1).coerceAtLeast(2)
        refPoints = sampled

        refKDist = DoubleArray(b)
        val neighbors = Array(b) { IntArray(effectiveK) }
        val neighborDists = Array(b) { DoubleArray(effectiveK) }

        for (i in 0 until b) {
            val dList = ArrayList<Pair<Int, Double>>(b - 1)
            for (j in 0 until b) {
                if (i != j) dList.add(j to euclidean(sampled[i], sampled[j]))
            }
            dList.sortBy { it.second }
            for (m in 0 until effectiveK) {
                neighbors[i][m] = dList[m].first
                neighborDists[i][m] = dList[m].second
            }
            refKDist[i] = dList[effectiveK - 1].second
        }

        refLrd = DoubleArray(b)
        for (i in 0 until b) {
            var reachSum = 0.0
            for (m in 0 until effectiveK) {
                val o = neighbors[i][m]
                reachSum += max(refKDist[o], neighborDists[i][m])
            }
            refLrd[i] = if (reachSum < 1e-12) 1e6 else effectiveK.toDouble() / reachSum
        }
    }

    fun scoreBatch(standardizedQueries: List<DoubleArray>): DoubleArray {
        val qn = standardizedQueries.size
        if (refPoints.size <= 2 || refLrd.isEmpty()) return DoubleArray(qn) { 1.0 }
        val b = refPoints.size
        val k = effectiveK

        return DoubleArray(qn) { qi ->
            val q = standardizedQueries[qi]
            val bestIdx = IntArray(k)
            val bestDist = DoubleArray(k) { Double.MAX_VALUE }
            for (j in 0 until b) {
                val d = euclidean(q, refPoints[j])
                if (d < bestDist[k - 1]) {
                    bestDist[k - 1] = d
                    bestIdx[k - 1] = j
                    var p = k - 1
                    while (p > 0 && bestDist[p] < bestDist[p - 1]) {
                        val td = bestDist[p - 1]; bestDist[p - 1] = bestDist[p]; bestDist[p] = td
                        val ti = bestIdx[p - 1]; bestIdx[p - 1] = bestIdx[p]; bestIdx[p] = ti
                        p--
                    }
                }
            }
            var reachSum = 0.0
            for (m in 0 until k) {
                reachSum += max(refKDist[bestIdx[m]], bestDist[m])
            }
            val lrdQ = if (reachSum < 1e-12) 1e6 else k.toDouble() / reachSum
            var ratioSum = 0.0
            for (m in 0 until k) {
                ratioSum += refLrd[bestIdx[m]] / lrdQ
            }
            (ratioSum / k.toDouble()).coerceIn(0.0, 20.0)
        }
    }

    /** Convenience method preserving direct API for single-batch scoring. */
    fun computeScores(standardizedData: List<DoubleArray>): DoubleArray {
        fitReference(standardizedData)
        return scoreBatch(standardizedData)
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