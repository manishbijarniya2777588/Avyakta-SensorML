package com.avyakta.sensorml.data.model

import androidx.room.Entity
import androidx.room.PrimaryKey

@Entity(tableName = "recording_sessions")
data class RecordingSession(
    @PrimaryKey
    val sessionId: String,
    val startTime: Long = System.currentTimeMillis(),
    val endTime: Long = 0L,
    val deviceModel: String = "",
    val androidVersion: String = "",
    val availableSensors: String = "",
    val requestedRateHz: Int = 10,
    val achievedRateHz: Double = 0.0,
    val observationCount: Int = 0,
    val hasGps: Boolean = false,
    val vehicleType: String = "Car",
    val status: String = "STOPPED", // RECORDING, PAUSED, STOPPED, IMPORTED, MANUAL
    val source: String = "sensor",  // sensor, manual, import
    val streamFilePath: String = "",
    val originalFilePath: String = "",
    val notes: String = ""
)
