package com.avyakta.sensorml.ml

import kotlin.math.ceil
import kotlin.math.ln
import kotlin.math.pow
import kotlin.math.sqrt
import kotlin.random.Random

/**
 * Genuine On-Device Unsupervised Isolation Forest (Liu et al., 2008).
 * Includes Z-score standardization fit on training data and pure-Kotlin serialization
 * (works identically on Android ART and local JVM unit tests).
 */
class IsolationForest(
    val nTrees: Int = 300,
    val subSampleSize: Int = 256,
    val randomSeed: Int? = null,
    val schemaVersion: String = FeatureSchema.V1_10D.versionId,
    val featureNames: List<String> = WindowFeatures.FEATURE_NAMES,
    val datasetVersion: String = "custom_stream"
) {
    private val trees = mutableListOf<ITreeNode>()
    var maxDepth: Int = 0
        private set
    var trainingSampleSize: Int = 0
        private set
    var featureMeans: DoubleArray = DoubleArray(0)
        private set
    var featureStds: DoubleArray = DoubleArray(0)
        private set

    val isTrained: Boolean get() = trees.isNotEmpty()

    sealed class ITreeNode {
        data class InternalNode(
            val left: ITreeNode,
            val right: ITreeNode,
            val splitFeature: Int,
            val splitValue: Double
        ) : ITreeNode()

        data class LeafNode(val size: Int) : ITreeNode()
    }

    fun fit(data: List<DoubleArray>) {
        require(data.isNotEmpty()) { "Training data cannot be empty" }
        val rng = if (randomSeed != null) Random(randomSeed) else Random.Default
        val dims = data[0].size

        featureMeans = DoubleArray(dims) { d -> data.sumOf { it[d] } / data.size.toDouble() }
        featureStds = DoubleArray(dims) { d ->
            val v = data.sumOf { (it[d] - featureMeans[d]).pow(2) } / data.size.toDouble()
            sqrt(v).let { if (it < 1e-9) 1.0 else it }
        }

        val scaledData = data.map { standardize(it) }
        trainingSampleSize = minOf(scaledData.size, subSampleSize).coerceAtLeast(2)
        maxDepth = ceil(ln(trainingSampleSize.toDouble()) / ln(2.0)).toInt().coerceAtLeast(1)

        trees.clear()
        val n = scaledData.size
        repeat(nTrees) {
            val sample = if (n <= trainingSampleSize) {
                scaledData
            } else if (n > trainingSampleSize * 4) {
                val picked = LinkedHashSet<Int>(trainingSampleSize * 2)
                while (picked.size < trainingSampleSize) {
                    picked.add(rng.nextInt(n))
                }
                picked.map { scaledData[it] }
            } else {
                scaledData.shuffled(rng).take(trainingSampleSize)
            }
            trees.add(buildTree(sample, 0, maxDepth, rng))
        }
    }

    fun standardize(x: DoubleArray): DoubleArray {
        if (featureMeans.size != x.size) return x
        return DoubleArray(x.size) { d -> (x[d] - featureMeans[d]) / featureStds[d] }
    }

    private fun buildTree(
        data: List<DoubleArray>,
        currentDepth: Int,
        maxDepth: Int,
        rng: Random
    ): ITreeNode {
        if (currentDepth >= maxDepth || data.size <= 1) {
            return ITreeNode.LeafNode(data.size)
        }

        val dims = data[0].size
        val candidates = (0 until dims).shuffled(rng)
        var chosenFeature = -1
        var minVal = 0.0
        var maxVal = 0.0

        for (f in candidates) {
            var lo = Double.MAX_VALUE
            var hi = -Double.MAX_VALUE
            for (row in data) {
                val v = row[f]
                if (v < lo) lo = v
                if (v > hi) hi = v
            }
            if (hi > lo + 1e-12) {
                chosenFeature = f
                minVal = lo
                maxVal = hi
                break
            }
        }

        if (chosenFeature == -1) {
            return ITreeNode.LeafNode(data.size)
        }

        val splitValue = minVal + rng.nextDouble() * (maxVal - minVal)
        val leftData = ArrayList<DoubleArray>(data.size / 2)
        val rightData = ArrayList<DoubleArray>(data.size / 2)

        for (row in data) {
            if (row[chosenFeature] < splitValue) {
                leftData.add(row)
            } else {
                rightData.add(row)
            }
        }

        if (leftData.isEmpty() || rightData.isEmpty()) {
            return ITreeNode.LeafNode(data.size)
        }

        return ITreeNode.InternalNode(
            left = buildTree(leftData, currentDepth + 1, maxDepth, rng),
            right = buildTree(rightData, currentDepth + 1, maxDepth, rng),
            splitFeature = chosenFeature,
            splitValue = splitValue
        )
    }

    fun isCompatibleWith(dims: Int, expectedSchemaVersion: String? = null): Boolean {
        if (!isTrained || featureMeans.size != dims) return false
        if (expectedSchemaVersion != null && schemaVersion != expectedSchemaVersion) return false
        return true
    }

    /**
     * Anomaly score s(x, psi) = 2^(-E(h(x)) / c(psi))
     * Values closer to 1.0 indicate strong isolation (anomalies).
     * Values <= 0.5 indicate normal points.
     */
    fun score(x: DoubleArray): Double {
        if (trees.isEmpty()) return 0.0
        require(x.size == featureMeans.size) {
            "Feature schema mismatch: model '$schemaVersion' expects ${featureMeans.size} dims, received ${x.size}."
        }
        val scaled = standardize(x)
        val avgPath = trees.sumOf { pathLength(scaled, it, 0) } / trees.size.toDouble()
        val c = cFactor(trainingSampleSize)
        if (c <= 0.0) return 0.5
        return 2.0.pow(-avgPath / c).coerceIn(0.0, 1.0)
    }

    private fun pathLength(x: DoubleArray, node: ITreeNode, currentDepth: Int): Double {
        return when (node) {
            is ITreeNode.LeafNode -> currentDepth.toDouble() + cFactor(node.size)
            is ITreeNode.InternalNode -> {
                if (x[node.splitFeature] < node.splitValue) {
                    pathLength(x, node.left, currentDepth + 1)
                } else {
                    pathLength(x, node.right, currentDepth + 1)
                }
            }
        }
    }

    private fun cFactor(n: Int): Double {
        if (n <= 1) return 0.0
        if (n == 2) return 1.0
        val eulerMascheroni = 0.5772156649
        return 2.0 * (ln((n - 1).toDouble()) + eulerMascheroni) - (2.0 * (n - 1).toDouble() / n.toDouble())
    }

    fun toJson(): String {
        val sb = StringBuilder()
        sb.append("{")
        sb.append("\"schemaVersion\":\"").append(schemaVersion).append("\",")
        sb.append("\"datasetVersion\":\"").append(datasetVersion).append("\",")
        sb.append("\"featureNames\":[").append(featureNames.joinToString(",") { "\"$it\"" }).append("],")
        sb.append("\"nTrees\":").append(nTrees).append(",")
        sb.append("\"subSampleSize\":").append(subSampleSize).append(",")
        sb.append("\"trainingSampleSize\":").append(trainingSampleSize).append(",")
        sb.append("\"maxDepth\":").append(maxDepth).append(",")
        sb.append("\"means\":[").append(featureMeans.joinToString(",")).append("],")
        sb.append("\"stds\":[").append(featureStds.joinToString(",")).append("],")
        sb.append("\"trees\":[")
        trees.forEachIndexed { idx, t ->
            if (idx > 0) sb.append(",")
            appendNodeJson(sb, t)
        }
        sb.append("]}")
        return sb.toString()
    }

    private fun appendNodeJson(sb: StringBuilder, node: ITreeNode) {
        when (node) {
            is ITreeNode.LeafNode -> {
                sb.append("{\"leaf\":true,\"size\":").append(node.size).append("}")
            }
            is ITreeNode.InternalNode -> {
                sb.append("{\"leaf\":false,\"f\":").append(node.splitFeature)
                    .append(",\"v\":").append(node.splitValue)
                    .append(",\"l\":")
                appendNodeJson(sb, node.left)
                sb.append(",\"r\":")
                appendNodeJson(sb, node.right)
                sb.append("}")
            }
        }
    }

    companion object {
        fun fromJson(json: String): IsolationForest {
            val parser = SimpleJsonReader(json)
            val root = parser.parseObject()
            val nTrees = (root["nTrees"] as Number).toInt()
            val subSample = (root["subSampleSize"] as Number).toInt()
            val schemaVer = root["schemaVersion"] as? String ?: FeatureSchema.V1_10D.versionId
            val dsVer = root["datasetVersion"] as? String ?: "legacy"
            @Suppress("UNCHECKED_CAST")
            val fNames = (root["featureNames"] as? List<String>) ?: WindowFeatures.featureNamesFor(FeatureSchema.fromVersion(schemaVer))
            val forest = IsolationForest(
                nTrees = nTrees,
                subSampleSize = subSample,
                schemaVersion = schemaVer,
                featureNames = fNames,
                datasetVersion = dsVer
            )
            forest.trainingSampleSize = (root["trainingSampleSize"] as Number).toInt()
            forest.maxDepth = (root["maxDepth"] as Number).toInt()

            @Suppress("UNCHECKED_CAST")
            val meansList = root["means"] as List<Number>
            forest.featureMeans = DoubleArray(meansList.size) { meansList[it].toDouble() }

            @Suppress("UNCHECKED_CAST")
            val stdsList = root["stds"] as List<Number>
            forest.featureStds = DoubleArray(stdsList.size) { stdsList[it].toDouble() }

            @Suppress("UNCHECKED_CAST")
            val treesList = root["trees"] as List<Map<String, Any?>>
            for (tMap in treesList) {
                forest.trees.add(nodeFromMap(tMap))
            }
            return forest
        }

        @Suppress("UNCHECKED_CAST")
        private fun nodeFromMap(map: Map<String, Any?>): ITreeNode {
            val isLeaf = map["leaf"] as Boolean
            return if (isLeaf) {
                ITreeNode.LeafNode((map["size"] as Number).toInt())
            } else {
                ITreeNode.InternalNode(
                    left = nodeFromMap(map["l"] as Map<String, Any?>),
                    right = nodeFromMap(map["r"] as Map<String, Any?>),
                    splitFeature = (map["f"] as Number).toInt(),
                    splitValue = (map["v"] as Number).toDouble()
                )
            }
        }
    }

    private class SimpleJsonReader(private val s: String) {
        private var pos = 0

        private fun skipWs() {
            while (pos < s.length && s[pos].isWhitespace()) pos++
        }

        fun parseValue(): Any? {
            skipWs()
            if (pos >= s.length) throw IllegalArgumentException("Unexpected EOF")
            return when (s[pos]) {
                '{' -> parseObject()
                '[' -> parseArray()
                '"' -> parseString()
                't', 'f' -> parseBoolean()
                'n' -> { pos += 4; null }
                else -> parseNumber()
            }
        }

        fun parseObject(): Map<String, Any?> {
            skipWs()
            pos++ // '{'
            val map = LinkedHashMap<String, Any?>()
            skipWs()
            if (pos < s.length && s[pos] == '}') { pos++; return map }
            while (pos < s.length) {
                skipWs()
                val key = parseString()
                skipWs()
                pos++ // ':'
                val value = parseValue()
                map[key] = value
                skipWs()
                if (pos < s.length && s[pos] == ',') {
                    pos++
                } else {
                    if (pos < s.length && s[pos] == '}') pos++
                    break
                }
            }
            return map
        }

        private fun parseArray(): List<Any?> {
            pos++ // '['
            val list = ArrayList<Any?>()
            skipWs()
            if (pos < s.length && s[pos] == ']') { pos++; return list }
            while (pos < s.length) {
                list.add(parseValue())
                skipWs()
                if (pos < s.length && s[pos] == ',') {
                    pos++
                } else {
                    if (pos < s.length && s[pos] == ']') pos++
                    break
                }
            }
            return list
        }

        private fun parseString(): String {
            pos++ // '"'
            val start = pos
            while (pos < s.length && s[pos] != '"') pos++
            val res = s.substring(start, pos)
            pos++ // '"'
            return res
        }

        private fun parseBoolean(): Boolean {
            return if (s.startsWith("true", pos)) { pos += 4; true } else { pos += 5; false }
        }

        private fun parseNumber(): Number {
            val start = pos
            while (pos < s.length && (s[pos].isDigit() || s[pos] in setOf('-', '+', '.', 'e', 'E'))) pos++
            val token = s.substring(start, pos)
            return if (token.contains('.') || token.contains('e') || token.contains('E')) {
                token.toDouble()
            } else {
                token.toLong()
            }
        }
    }
}
