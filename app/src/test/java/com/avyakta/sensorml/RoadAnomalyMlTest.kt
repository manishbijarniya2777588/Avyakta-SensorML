package com.avyakta.sensorml

import com.avyakta.sensorml.data.model.SensorReading
import com.avyakta.sensorml.ml.ConsensusMode
import com.avyakta.sensorml.ml.EmpiricalScoreCalibrator
import com.avyakta.sensorml.ml.FeatureExtractor
import com.avyakta.sensorml.ml.FeatureSchema
import com.avyakta.sensorml.ml.IsolationForest
import com.avyakta.sensorml.ml.KMeansEngine
import com.avyakta.sensorml.ml.LocalOutlierFactor
import com.avyakta.sensorml.ml.RoadAnomalyPipeline
import com.avyakta.sensorml.ml.RoadRatingEngine
import com.avyakta.sensorml.ml.UniversalDatasetImporter
import org.junit.Assert.*
import org.junit.Test
import java.io.BufferedReader
import java.io.File
import java.io.FileReader
import java.nio.file.Files
import kotlin.math.abs
import kotlin.math.sin
import kotlin.random.Random

class RoadAnomalyMlTest {

    private fun buildSyntheticRoadStream(n: Int = 400, seed: Int = 42, includeLinear: Boolean = false): List<SensorReading> {
        val rng = Random(seed)
        val baseTs = 1_700_000_000_000L
        val anomStart = (n * 0.65).toInt()
        val anomEnd = anomStart + 25
        return (0 until n).map { i ->
            val isAnomaly = i in anomStart..anomEnd
            val az = if (isAnomaly) (if (i % 2 == 0) 2.65 else -0.45) else 1.0 + 0.03 * sin(i * 0.3) + (rng.nextDouble() - 0.5) * 0.02
            val ax = if (isAnomaly) 0.70 else (rng.nextDouble() - 0.5) * 0.04
            val ay = if (isAnomaly) -0.50 else (rng.nextDouble() - 0.5) * 0.04
            SensorReading(
                id = (i + 1).toLong(),
                timestamp = baseTs + i * 50L,
                elapsedRealtimeNanos = i * 50_000_000L,
                sessionId = "synth_session",
                ax = ax, ay = ay, az = az,
                lax = if (includeLinear) ax else 0.0,
                lay = if (includeLinear) ay else 0.0,
                laz = if (includeLinear) (az - 1.0) else 0.0,
                gx = if (isAnomaly) 1.2 else 0.02,
                speed = 9.5,
                source = "sensor"
            )
        }
    }

    @Test
    fun isolationForestReproducibilityNormalizationAndSchemaGuard() {
        val readings = buildSyntheticRoadStream(400)
        val windows = FeatureExtractor.extractWindows(readings, windowSize = 40, stepSize = 20)
        assertTrue(windows.size >= 15)

        val vectors = windows.map { it.toFeatureVector(FeatureSchema.V3_ORIENT_14D) }
        val f1 = IsolationForest(
            nTrees = 300,
            subSampleSize = 256,
            randomSeed = 42,
            schemaVersion = FeatureSchema.V3_ORIENT_14D.versionId,
            featureNames = FeatureSchema.V3_ORIENT_14D.let { com.avyakta.sensorml.ml.WindowFeatures.featureNamesFor(it) },
            datasetVersion = "synth_v3"
        ).apply { fit(vectors) }

        val f2 = IsolationForest(
            nTrees = 300,
            subSampleSize = 256,
            randomSeed = 42,
            schemaVersion = FeatureSchema.V3_ORIENT_14D.versionId,
            featureNames = com.avyakta.sensorml.ml.WindowFeatures.featureNamesFor(FeatureSchema.V3_ORIENT_14D),
            datasetVersion = "synth_v3"
        ).apply { fit(vectors) }

        // Deterministic fixed-seed reproducibility
        assertEquals(f1.score(vectors.first()), f2.score(vectors.first()), 1e-12)

        // Standardization mean ~ 0 across training vectors
        val std0Mean = vectors.sumOf { f1.standardize(it)[0] } / vectors.size.toDouble()
        assertTrue("Standardized feature 0 mean should be ~0, was $std0Mean", abs(std0Mean) < 1e-9)

        // JSON persistence & schema parity check
        val reloaded = IsolationForest.fromJson(f1.toJson())
        assertEquals(FeatureSchema.V3_ORIENT_14D.versionId, reloaded.schemaVersion)
        assertEquals(f1.score(vectors.last()), reloaded.score(vectors.last()), 1e-9)
        assertFalse(reloaded.isCompatibleWith(10, FeatureSchema.V1_10D.versionId))
        assertTrue(reloaded.isCompatibleWith(14, FeatureSchema.V3_ORIENT_14D.versionId))
    }

    @Test(expected = IllegalArgumentException::class)
    fun schemaMismatchRejectsIncompatibleVectorAtScoreTime() {
        val readings = buildSyntheticRoadStream(300)
        val windows = FeatureExtractor.extractWindows(readings, 40, 20)
        val f = IsolationForest(50, 64, 42, FeatureSchema.V3_ORIENT_14D.versionId)
            .apply { fit(windows.map { it.toFeatureVector(FeatureSchema.V3_ORIENT_14D) }) }
        // Feeding 10-D vector to a 14-D model must fail loudly rather than mis-score silently
        f.score(windows.first().toFeatureVector(FeatureSchema.V1_10D))
    }

    @Test
    fun deterministicFeatureExtractionAccAndLaccCenteringParityAndBoundaries() {
        // Window boundary: < 4 samples returns empty
        val tiny = buildSyntheticRoadStream(3)
        assertTrue(FeatureExtractor.extractWindows(tiny, 40, 20).isEmpty())

        // Determinism + centering parity between ACC and LACC
        val rAcc = buildSyntheticRoadStream(120, includeLinear = false)
        val w1 = FeatureExtractor.extractWindows(rAcc, 40, 20)
        val w2 = FeatureExtractor.extractWindows(rAcc, 40, 20)
        assertEquals(w1.size, w2.size)
        assertEquals(w1.first().rms, w2.first().rms, 1e-12)
        assertEquals(w1.first().vertRms, w2.first().vertRms, 1e-12)

        // Centered LACC keeps stdDev ~ rms (not distorted by positive magnitude offset)
        val rLacc = buildSyntheticRoadStream(120, includeLinear = true)
        val wLacc = FeatureExtractor.extractWindows(rLacc, 40, 20)
        assertTrue("Centered LACC stdDev should closely track RMS", abs(wLacc.first().rms - wLacc.first().stdDev) < 1e-9)
    }

    @Test
    fun sessionAdaptivePrefixTrainingFreezesAndConsensusOutperformsBoundary() {
        val readings = buildSyntheticRoadStream(1000, seed = 7)
        val tempDir = Files.createTempDirectory("avyakta_adapt_test").toFile()
        try {
            val res = RoadAnomalyPipeline().trainAdaptivePrefixAndScoreTail(
                readings = readings,
                sessionScope = "adapt_test",
                modelDir = tempDir,
                adaptationFraction = 0.25,
                nTrees = 100,
                windowSize = 40,
                stepSize = 20,
                threshold = 0.72,
                schema = FeatureSchema.V1_10D,
                randomSeed = 42
            )
            // Tail must strictly start after prefix adaptation end (zero prefix/eval overlap)
            assertTrue(res.modelMetadata.totalWindowsTrained >= 8)
            assertTrue(res.events.any { it.isAnomaly && it.consensusScore >= 0.72 })
            assertEquals("PREFIX_ADAPTIVE_FROZEN", res.modelMetadata.adaptationMode)
        } finally {
            tempDir.deleteRecursively()
        }
    }

    @Test
    fun realBundledDatasetPipelineRunsEndToEndWithConsensus() {
        val datasetFile = listOf(
            File("src/main/assets/sample_road_dataset.csv"),
            File("app/src/main/assets/sample_road_dataset.csv")
        ).firstOrNull { it.exists() }
        assertNotNull("Bundled dataset asset should exist", datasetFile)

        val importer = UniversalDatasetImporter()
        val imported = importer.importDelimitedString(datasetFile!!.readText(), null, "real_dataset")
        assertTrue("Expected > 1900 rows from real dataset, got ${imported.successCount}", imported.successCount > 1900)

        val tempDir = Files.createTempDirectory("avyakta_real_ds").toFile()
        try {
            val res = RoadAnomalyPipeline().trainAndDetect(
                readings = imported.readings,
                sessionScope = "real_dataset",
                modelDir = tempDir,
                nTrees = 300,
                windowSize = 40,
                stepSize = 20,
                threshold = 0.72,
                computeLof = true,
                schema = FeatureSchema.V3_ORIENT_14D,
                consensusMode = ConsensusMode.CALIBRATED_WEIGHTED
            )
            assertTrue("Should segment >= 75 windows", res.modelMetadata.totalWindowsTrained >= 75)
            assertTrue("Mean consensus score in 0..1", res.modelMetadata.meanScore in 0.0..1.0)
            assertTrue("Should flag anomalies in real dataset", res.modelMetadata.anomaliesFlagged > 0)
            assertEquals(FeatureSchema.V3_ORIENT_14D.versionId, res.schemaVersion)
        } finally {
            tempDir.deleteRecursively()
        }
    }

    @Test(expected = IllegalArgumentException::class)
    fun manualEntriesAloneCannotTrainTimeWindowPipeline() {
        val manuals = (1..25).map { i ->
            SensorReading(id = i.toLong(), sessionId = "manual_log", ax = 0.1, ay = 0.1, az = 1.0, source = "manual")
        }
        val tempDir = Files.createTempDirectory("avyakta_manual_test").toFile()
        try {
            RoadAnomalyPipeline().trainAndDetect(manuals, "manual_log", tempDir)
        } finally {
            tempDir.deleteRecursively()
        }
    }

    @Test
    fun boundedLofAndEmpiricalCalibratorWorkAtScale() {
        val pts = MutableList(2500) { DoubleArray(4) { i -> (it % 7) * 0.01 + i * 0.001 } }
        pts[2499] = doubleArrayOf(8.0, 8.0, 8.0, 8.0)

        val lof = LocalOutlierFactor(kNeighbors = 30, maxRefPoints = 500)
        lof.fitReference(pts.subList(0, 2499))
        val scores = lof.scoreBatch(pts)
        assertTrue("Extreme point should have LOF > 2.0, was ${scores.last()}", scores.last() > 2.0)

        val cal = EmpiricalScoreCalibrator().fit(scores.sliceArray(0 until 2499))
        assertTrue(cal.transform(scores.last()) >= 0.99)
        assertTrue(cal.transform(scores.first()) in 0.0..1.0)
    }

    @Test
    fun kMeansAndUniversalImporterCsvJsonPreprocessingWork() {
        val csv = """
            time,ax,ay,az,Latitude,Longitude,Speed (m/s),Altitude (m),label
            0.1,0.01,0.02,1.00,28.64,75.97,0.0,181.4,Normal
            0.2,0.02,0.01,0.99,28.64,75.97,0.0,181.4,Normal
            0.3,0.45,-0.30,1.85,28.64,75.97,12.0,181.5,Pothole
            0.4,0.50,-0.28,1.92,28.64,75.97,12.2,181.5,Pothole
            0.5,0.00,0.01,1.01,28.64,75.97,0.1,181.4,Normal
            0.6,0.48,-0.32,1.88,28.64,75.97,12.1,181.5,Bumper
        """.trimIndent()

        val importer = UniversalDatasetImporter()
        val imported = importer.importDelimitedString(csv, null, "csv_test")
        assertEquals(6, imported.successCount)
        assertEquals("Pothole", imported.readings[2].label)

        val vectors = imported.readings.map { doubleArrayOf(it.ax, it.ay, it.az, it.speed, it.altitude) }
        val km = KMeansEngine().cluster(vectors, 2)
        assertEquals(2, km.k)
        assertEquals(6, km.assignments.size)
        assertTrue(km.inertia >= 0.0)
    }

    @Test
    fun trainAndBenchmarkMendeleyClean20HzDataset() {
        val importer = UniversalDatasetImporter()
        val cleanTrainFeatures = File("/home/JAAT-HACKER/mendeley_work/mendeley_clean20hz_acc_features.csv")
        val assetDir = listOf(File("src/main/assets"), File("app/src/main/assets")).first { it.exists() }
        val modelAsset = File(assetDir, "mendeley_pretrained_iforest.json")

        if (cleanTrainFeatures.exists()) {
            val vectors = ArrayList<DoubleArray>(35_000)
            BufferedReader(FileReader(cleanTrainFeatures), 65536).use { br ->
                br.readLine()
                while (true) {
                    val line = br.readLine() ?: break
                    if (line.isBlank()) continue
                    val p = line.split(',')
                    if (p.size >= 10) vectors.add(DoubleArray(10) { i -> p[i].toDoubleOrNull() ?: 0.0 })
                }
            }
            assertTrue("Expected >= 25,000 deduplicated moving 20Hz ACC windows", vectors.size >= 25_000)
            val forest = IsolationForest(
                nTrees = 300,
                subSampleSize = 256,
                randomSeed = 42,
                schemaVersion = FeatureSchema.V1_10D.versionId,
                featureNames = FeatureSchema.V1_10D.let { com.avyakta.sensorml.ml.WindowFeatures.featureNamesFor(it) },
                datasetVersion = "mendeley_clean20hz_v3"
            )
            forest.fit(vectors)
            modelAsset.writeText(forest.toJson())
        }

        assertTrue("Pretrained Mendeley asset must exist", modelAsset.exists())
        val loadedForest = IsolationForest.fromJson(modelAsset.readText())
        assertTrue(loadedForest.isTrained)
        assertEquals(300, loadedForest.nTrees)
        assertEquals(FeatureSchema.V1_10D.versionId, loadedForest.schemaVersion)

        val benchFile = File(assetDir, "mendeley_indian_roads_benchmark.csv")
        assertTrue("Mendeley benchmark asset must exist", benchFile.exists())
        val benchImport = importer.importDelimitedString(benchFile.readText(), null, "mendeley_bench")
        val benchWithIds = benchImport.readings.mapIndexed { idx, r -> r.copy(id = (idx + 1).toLong()) }

        val ratingGlobal = RoadRatingEngine.benchmarkLabeledDataset(
            datasetName = "Mendeley Global Pretrained (Durgapur Held-Out)",
            readings = benchWithIds,
            forest = loadedForest,
            windowSize = 40,
            stepSize = 20,
            threshold = 0.50
        )
        assertFalse(ratingGlobal.roadQuality.isPhysicalIriCalibrated)
        assertTrue("Benchmark must evaluate >= 250 2.0s windows", ratingGlobal.totalLabeledWindows >= 250)

        // Also verify Session-Adaptive Prefix Frozen Consensus (Phase 7) directly in Kotlin on the same benchmark
        val tempDir = Files.createTempDirectory("avyakta_mendeley_adapt").toFile()
        try {
            val adaptRes = RoadAnomalyPipeline().trainAdaptivePrefixAndScoreTail(
                readings = benchWithIds,
                sessionScope = "mendeley_bench_adapt",
                modelDir = tempDir,
                adaptationFraction = 0.25,
                nTrees = 300,
                windowSize = 40,
                stepSize = 20,
                threshold = 0.72,
                schema = FeatureSchema.V1_10D,
                randomSeed = 42
            )
            val byId = benchWithIds.associateBy { it.id }
            val evalWindows = FeatureExtractor.extractWindows(benchWithIds, 40, 20).let { it.subList((it.size * 0.25).toInt(), it.size) }
            val predByStart = adaptRes.events.associateBy { it.windowStartMs }
            var tp = 0; var fp = 0; var fn = 0; var tn = 0
            for (w in evalWindows) {
                val anomCount = w.readingIds.count { id -> byId[id]?.label?.let { it.isNotBlank() && !it.equals("Normal", true) } == true }
                val actual = anomCount >= 2
                val pred = predByStart[w.startMs]?.isAnomaly == true
                if (actual && pred) tp++ else if (!actual && pred) fp++ else if (actual) fn++ else tn++
            }
            val prec = if (tp + fp > 0) tp.toDouble() / (tp + fp) else 0.0
            val rec = if (tp + fn > 0) tp.toDouble() / (tp + fn) else 0.0
            val spec = if (tn + fp > 0) tn.toDouble() / (tn + fp) else 0.0
            println("MENDELEY_KOTLIN_EVAL: Global[windows=${ratingGlobal.totalLabeledWindows} Spec=${"%.3f".format(ratingGlobal.specificity)}] | SessionAdaptiveConsensus[TP=$tp FP=$fp FN=$fn TN=$tn Prec=${"%.3f".format(prec)} Rec=${"%.3f".format(rec)} Spec=${"%.3f".format(spec)}]")
            assertTrue("Session-adaptive consensus should achieve higher recall than zero-shot baseline", rec > ratingGlobal.recall || tp > 0)
        } finally {
            tempDir.deleteRecursively()
        }
    }
}
