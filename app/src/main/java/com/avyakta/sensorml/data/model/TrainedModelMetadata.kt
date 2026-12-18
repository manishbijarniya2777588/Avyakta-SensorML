package com.avyakta.sensorml.data.model

import androidx.room.Entity
import androidx.room.PrimaryKey

@Entity(tableName = "trained_models")
data class TrainedModelMetadata(
    @PrimaryKey
    val modelId: String,
    val createdAt: Long = System.currentTimeMillis(),
    val trainingSessionScope: String = "all",
    val schemaVersion: String = "v1_10d",
    val datasetVersion: String = "mendeley_v2_20hz",
    val adaptationMode: String = "LOCAL_CONSENSUS",
    val nTrees: Int = 300,
    val subSampleSize: Int = 256,
    val windowSizeSamples: Int = 40,
    val stepSizeSamples: Int = 20,
    val totalWindowsTrained: Int = 0,
    val totalObservationsUsed: Int = 0,
    val anomalyThreshold: Double = 0.72,
    val meanScore: Double = 0.0,
    val maxScore: Double = 0.0,
    val anomaliesFlagged: Int = 0,
    val modelFilePath: String = "",
    val featureNames: String = "rms,stdDev,variance,peakAccel,peakToPeak,signalEnergy,skewness,kurtosis,gyroRms,meanSpeed"
)
