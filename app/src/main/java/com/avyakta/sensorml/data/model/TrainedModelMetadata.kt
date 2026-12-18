package com.avyakta.sensorml.data.model

import androidx.room.Entity
import androidx.room.PrimaryKey

@Entity(tableName = "trained_models")
data class TrainedModelMetadata(
    @PrimaryKey
    val modelId: String,
    val createdAt: Long = System.currentTimeMillis(),
    val trainingSessionScope: String = "all",
    val nTrees: Int = 100,
    val subSampleSize: Int = 256,
    val windowSizeSamples: Int = 20,
    val stepSizeSamples: Int = 10,
    val totalWindowsTrained: Int = 0,
    val totalObservationsUsed: Int = 0,
    val anomalyThreshold: Double = 0.60,
    val meanScore: Double = 0.0,
    val maxScore: Double = 0.0,
    val anomaliesFlagged: Int = 0,
    val modelFilePath: String = "",
    val featureNames: String = "rms,stdDev,variance,peakAccel,peakToPeak,signalEnergy,skewness,kurtosis,gyroRms,meanSpeed"
)
