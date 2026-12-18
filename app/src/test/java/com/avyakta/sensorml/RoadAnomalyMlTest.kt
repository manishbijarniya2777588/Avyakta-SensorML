package com.avyakta.sensorml

import com.avyakta.sensorml.data.model.SensorReading
import com.avyakta.sensorml.ml.FeatureExtractor
import com.avyakta.sensorml.ml.IsolationForest
import com.avyakta.sensorml.ml.KMeansEngine
import com.avyakta.sensorml.ml.LocalOutlierFactor
import com.avyakta.sensorml.ml.RoadAnomalyPipeline
import com.avyakta.sensorml.ml.UniversalDatasetImporter
import org.junit.Assert.*
import org.junit.Test
import java.io.File
import java.nio.file.Files
import kotlin.math.sin
import kotlin.random.Random

class RoadAnomalyMlTest {

    @Test
    fun isolationForestIsolatesRoadPotholeSpikesAndPersistsJson() {
        val rng = Random(42)
        val readings = mutableListOf<SensorReading>()
        val baseTs = 1_700_000_000_000L

        for (i in 0 until 300) {
            val isAnomalyWindow = i in 140..155
            val az = if (isAnomalyWindow) {
                if (i % 2 == 0) 2.85 else -0.65
            } else {
                1.0 + 0.03 * sin(i * 0.3) + (rng.nextDouble() - 0.5) * 0.02
            }
            val ax = if (isAnomalyWindow) 0.75 else (rng.nextDouble() - 0.5) * 0.04
            val ay = if (isAnomalyWindow) -0.55 else (rng.nextDouble() - 0.5) * 0.04

            readings.add(
                SensorReading(
                    id = (i + 1).toLong(),
                    timestamp = baseTs + i * 50L,
                    elapsedRealtimeNanos = (i * 50_000_000L),
                    sessionId = "test_session",
                    ax = ax,
                    ay = ay,
                    az = az,
                    gx = if (isAnomalyWindow) 1.4 else 0.02,
                    speed = 11.2,
                    source = "sensor"
                )
            )
        }

        val windows = FeatureExtractor.extractWindows(readings, windowSize = 20, stepSize = 10)
        assertTrue("Expected >= 20 windows", windows.size >= 20)

        val tempDir = Files.createTempDirectory("avyakta_ml_test").toFile()
        try {
            val pipeline = RoadAnomalyPipeline()
            val result = pipeline.trainAndDetect(
                readings = readings,
                sessionScope = "test_session",
                modelDir = tempDir,
                nTrees = 100,
                windowSize = 20,
                stepSize = 10,
                threshold = 0.58,
                computeLof = true
            )

            assertTrue("Model file should exist", File(result.modelMetadata.modelFilePath).exists())
            assertTrue("Should flag at least one anomaly", result.events.any { it.isAnomaly })

            val topEvent = result.events.first()
            assertTrue("Top IF score should exceed normal 0.5", topEvent.iforestScore > 0.55)
            assertTrue("Peak accel of top anomaly should exceed 0.5g", topEvent.peakAccel > 0.5)
            assertTrue("LOF score should be computed", topEvent.lofScore > 0.0)

            val reloaded = IsolationForest.fromJson(File(result.modelMetadata.modelFilePath).readText())
            val sampleVec = windows.first().toFeatureVector()
            assertEquals(result.forest.score(sampleVec), reloaded.score(sampleVec), 1e-9)
        } finally {
            tempDir.deleteRecursively()
        }
    }

    @Test
    fun realBundledDatasetPipelineRunsEndToEnd() {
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
                nTrees = 100,
                windowSize = 20,
                stepSize = 10,
                threshold = 0.60,
                computeLof = true
            )
            assertTrue("Should segment >= 150 windows", res.modelMetadata.totalWindowsTrained >= 150)
            assertTrue("Mean score should be valid (0..1)", res.modelMetadata.meanScore in 0.0..1.0)
            assertTrue("Max score should be > 0.5", res.modelMetadata.maxScore > 0.5)
            assertTrue("Should flag anomalies in real dataset", res.modelMetadata.anomaliesFlagged > 0)
        } finally {
            tempDir.deleteRecursively()
        }
    }

    @Test(expected = IllegalArgumentException::class)
    fun manualEntriesAloneCannotTrainTimeWindowPipeline() {
        val manuals = (1..25).map { i ->
            SensorReading(
                id = i.toLong(),
                sessionId = "manual_log",
                ax = 0.1, ay = 0.1, az = 1.0,
                source = "manual"
            )
        }
        val tempDir = Files.createTempDirectory("avyakta_manual_test").toFile()
        try {
            RoadAnomalyPipeline().trainAndDetect(manuals, "manual_log", tempDir)
        } finally {
            tempDir.deleteRecursively()
        }
    }

    @Test
    fun lofDetectsOutlierPoint() {
        val pts = mutableListOf<DoubleArray>()
        val rng = Random(7)
        repeat(30) {
            pts.add(doubleArrayOf(rng.nextDouble() * 0.1, rng.nextDouble() * 0.1))
        }
        pts.add(doubleArrayOf(5.0, 5.0))
        val scores = LocalOutlierFactor(kNeighbors = 5).computeScores(pts)
        assertTrue("Outlier LOF should be significantly > 1.5, was ${scores.last()}", scores.last() > 1.5)
    }

    @Test
    fun kMeansAndUniversalImporterWorkOnCsv() {
        val csv = """
            time,ax,ay,az,Latitude,Longitude,Speed (m/s),Altitude (m)
            0.1,0.01,0.02,1.00,28.64,75.97,0.0,181.4
            0.2,0.02,0.01,0.99,28.64,75.97,0.0,181.4
            0.3,0.45,-0.30,1.85,28.64,75.97,12.0,181.5
            0.4,0.50,-0.28,1.92,28.64,75.97,12.2,181.5
            0.5,0.00,0.01,1.01,28.64,75.97,0.1,181.4
            0.6,0.48,-0.32,1.88,28.64,75.97,12.1,181.5
        """.trimIndent()

        val importer = UniversalDatasetImporter()
        val imported = importer.importDelimitedString(csv, null, "csv_test")
        assertEquals(6, imported.successCount)

        val vectors = imported.readings.map { doubleArrayOf(it.ax, it.ay, it.az, it.speed, it.altitude) }
        val km = KMeansEngine().cluster(vectors, 2)
        assertEquals(2, km.k)
        assertEquals(6, km.assignments.size)
        assertTrue(km.inertia >= 0.0)
    }
}
