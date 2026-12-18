package com.avyakta.sensorml.data.model

import androidx.room.Entity
import androidx.room.PrimaryKey

@Entity(tableName = "anomaly_events")
data class AnomalyEvent(
    @PrimaryKey(autoGenerate = true)
    val id: Long = 0,
    val sessionId: String = "",
    val modelId: String = "",
    val windowStartMs: Long = 0L,
    val windowEndMs: Long = 0L,
    val sampleCount: Int = 0,
    val iforestScore: Double = 0.0,
    val lofScore: Double = 0.0,
    val consensusScore: Double = 0.0,
    val isAnomaly: Boolean = false,
    val severity: String = "LOW", // LOW, MEDIUM, HIGH, CRITICAL
    val heuristicType: String = "Unusual Vibration", // Heuristic interpretation only
    val contributingFeatures: String = "",
    val rms: Double = 0.0,
    val stdDev: Double = 0.0,
    val variance: Double = 0.0,
    val peakAccel: Double = 0.0,
    val peakToPeak: Double = 0.0,
    val signalEnergy: Double = 0.0,
    val skewness: Double = 0.0,
    val kurtosis: Double = 0.0,
    val latitude: Double = 0.0,
    val longitude: Double = 0.0,
    val speed: Double = 0.0,
    val createdAt: Long = System.currentTimeMillis()
)
