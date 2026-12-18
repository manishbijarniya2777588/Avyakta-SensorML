package com.avyakta.sensorml.ml

import kotlin.math.sqrt
import kotlin.math.abs
import kotlin.random.Random

data class KMeansResult(
    val centroids: List<DoubleArray>,
    val assignments: IntArray,
    val inertia: Double,
    val silhouetteScore: Double,
    val iterations: Int,
    val k: Int
)

class KMeansEngine {

    companion object {
        private const val MAX_ITERATIONS = 150
        private const val CONVERGENCE_TOLERANCE = 1e-6
        private const val N_INIT = 5 // number of restarts
    }

    /**
     * Run K-Means clustering with k-means++ initialization, multiple restarts.
     * @param data List of feature vectors (must all have same length)
     * @param k Number of clusters
     * @return Best KMeansResult across N_INIT restarts
     */
    fun cluster(data: List<DoubleArray>, k: Int): KMeansResult {
        require(data.isNotEmpty()) { "Data must not be empty" }
        require(k >= 2) { "k must be at least 2" }
        require(k <= data.size) { "k must be <= data size" }

        val dims = data[0].size

        // Normalize data for better clustering
        val (normalizedData, means, stds) = normalize(data)

        var bestResult: KMeansResult? = null

        repeat(N_INIT) {
            val centroids = kMeansPlusPlus(normalizedData, k)
            val result = runLloyds(normalizedData, centroids, k, dims)
            if (bestResult == null || result.inertia < bestResult!!.inertia) {
                bestResult = result
            }
        }

        val result = bestResult!!
        // Denormalize centroids
        val denormCentroids = result.centroids.map { c ->
            DoubleArray(dims) { i -> c[i] * stds[i] + means[i] }
        }

        val silhouette = if (data.size > k && data.size > 2) {
            computeSilhouette(normalizedData, result.assignments, k)
        } else 0.0

        return result.copy(centroids = denormCentroids, silhouetteScore = silhouette)
    }

    private fun normalize(data: List<DoubleArray>): Triple<List<DoubleArray>, DoubleArray, DoubleArray> {
        val n = data.size
        val dims = data[0].size
        val means = DoubleArray(dims) { d -> data.sumOf { it[d] } / n }
        val stds = DoubleArray(dims) { d ->
            val variance = data.sumOf { (it[d] - means[d]) * (it[d] - means[d]) } / n
            sqrt(variance).let { if (it < 1e-10) 1.0 else it }
        }
        val normalized = data.map { row ->
            DoubleArray(dims) { d -> (row[d] - means[d]) / stds[d] }
        }
        return Triple(normalized, means, stds)
    }

    private fun kMeansPlusPlus(data: List<DoubleArray>, k: Int): List<DoubleArray> {
        val centroids = mutableListOf<DoubleArray>()
        // Pick first centroid randomly
        centroids.add(data[Random.nextInt(data.size)].copyOf())

        repeat(k - 1) {
            // Compute distances to nearest centroid
            val distances = DoubleArray(data.size) { i ->
                centroids.minOf { c -> squaredDistance(data[i], c) }
            }
            val totalDist = distances.sum()
            // Pick next centroid with probability proportional to distance squared
            var r = Random.nextDouble() * totalDist
            var idx = 0
            for (i in distances.indices) {
                r -= distances[i]
                if (r <= 0.0) { idx = i; break }
            }
            centroids.add(data[idx].copyOf())
        }
        return centroids
    }

    private fun runLloyds(data: List<DoubleArray>, initialCentroids: List<DoubleArray>, k: Int, dims: Int): KMeansResult {
        val centroids = initialCentroids.map { it.copyOf() }.toMutableList()
        val assignments = IntArray(data.size) { 0 }
        var iterations = 0

        repeat(MAX_ITERATIONS) { iter ->
            iterations = iter + 1
            var changed = false

            // Assignment step
            for (i in data.indices) {
                val nearest = (0 until k).minByOrNull { c -> squaredDistance(data[i], centroids[c]) }!!
                if (assignments[i] != nearest) {
                    assignments[i] = nearest
                    changed = true
                }
            }

            if (!changed && iter > 0) return@repeat

            // Update step: recompute centroids
            val newCentroids = Array(k) { DoubleArray(dims) }
            val counts = IntArray(k)
            for (i in data.indices) {
                val c = assignments[i]
                counts[c]++
                for (d in 0 until dims) newCentroids[c][d] += data[i][d]
            }
            var maxShift = 0.0
            for (c in 0 until k) {
                if (counts[c] > 0) {
                    for (d in 0 until dims) newCentroids[c][d] /= counts[c]
                } else {
                    // Reinitialize empty cluster to random point
                    newCentroids[c] = data[Random.nextInt(data.size)].copyOf()
                }
                val shift = squaredDistance(centroids[c], newCentroids[c])
                maxShift = maxOf(maxShift, shift)
                centroids[c] = newCentroids[c]
            }
            if (maxShift < CONVERGENCE_TOLERANCE) return@repeat
        }

        // Compute inertia (WCSS)
        val inertia = data.indices.sumOf { i -> squaredDistance(data[i], centroids[assignments[i]]) }

        return KMeansResult(
            centroids = centroids,
            assignments = assignments,
            inertia = inertia,
            silhouetteScore = 0.0, // computed later
            iterations = iterations,
            k = k
        )
    }

    private fun computeSilhouette(data: List<DoubleArray>, assignments: IntArray, k: Int): Double {
        val n = data.size
        if (n < 3) return 0.0

        // For performance, sample at most 500 points
        val indices = if (n > 500) (0 until n).shuffled().take(500) else (0 until n).toList()

        val scores = indices.map { i ->
            val ci = assignments[i]
            // a(i): mean distance to same cluster
            val sameCluster = indices.filter { j -> j != i && assignments[j] == ci }
            val a = if (sameCluster.isEmpty()) 0.0 else sameCluster.sumOf { j -> euclideanDistance(data[i], data[j]) } / sameCluster.size

            // b(i): min mean distance to any other cluster
            val b = (0 until k).filter { it != ci }.minOfOrNull { otherC ->
                val otherCluster = indices.filter { j -> assignments[j] == otherC }
                if (otherCluster.isEmpty()) Double.MAX_VALUE
                else otherCluster.sumOf { j -> euclideanDistance(data[i], data[j]) } / otherCluster.size
            } ?: 0.0

            val denom = maxOf(a, b)
            if (denom < 1e-10) 0.0 else (b - a) / denom
        }
        return if (scores.isEmpty()) 0.0 else scores.average()
    }

    private fun squaredDistance(a: DoubleArray, b: DoubleArray): Double {
        var sum = 0.0
        for (i in a.indices) {
            val diff = a[i] - b[i]
            sum += diff * diff
        }
        return sum
    }

    private fun euclideanDistance(a: DoubleArray, b: DoubleArray): Double = sqrt(squaredDistance(a, b))

    /**
     * Find optimal k using elbow method (returns suggested k from 2..maxK)
     */
    fun findOptimalK(data: List<DoubleArray>, maxK: Int = 6): Int {
        if (data.size < 4) return 2
        val normalizedData = normalize(data).first
        val inertias = (2..minOf(maxK, data.size)).map { k ->
            val centroids = kMeansPlusPlus(normalizedData, k)
            runLloyds(normalizedData, centroids, k, normalizedData[0].size).inertia
        }
        // Find elbow: largest drop in inertia improvement
        if (inertias.size < 2) return 2
        val drops = (1 until inertias.size).map { i ->
            val prev = if (i > 1) inertias[i-1] - inertias[i] else inertias[0]
            if (i == 1) 0.0 else (inertias[i-1] - inertias[i]) / (inertias[0] - inertias.last() + 1e-10)
        }
        val elbowIdx = drops.indices.maxByOrNull { i ->
            if (i == 0) 0.0 else drops[i-1] - drops[i]
        } ?: 0
        return elbowIdx + 2
    }
}
