package com.avyakta.sensorml.data.model

import androidx.room.Entity
import androidx.room.PrimaryKey

@Entity(tableName = "sensor_readings")
data class SensorReading(
    @PrimaryKey(autoGenerate = true)
    val id: Long = 0,
    val timestamp: Long = System.currentTimeMillis(),
    val elapsedRealtimeNanos: Long = 0L,
    val sessionId: String = "",
    // Accelerometer (g units)
    val ax: Double = 0.0,
    val ay: Double = 0.0,
    val az: Double = 0.0,
    // Linear Accelerometer (g units, gravity removed)
    val lax: Double = 0.0,
    val lay: Double = 0.0,
    val laz: Double = 0.0,
    // Gyroscope (rad/s)
    val gx: Double = 0.0,
    val gy: Double = 0.0,
    val gz: Double = 0.0,
    // Magnetometer (uT)
    val mx: Double = 0.0,
    val my: Double = 0.0,
    val mz: Double = 0.0,
    // Rotation vector (unitless)
    val rvX: Double = 0.0,
    val rvY: Double = 0.0,
    val rvZ: Double = 0.0,
    // GPS
    val latitude: Double = 0.0,
    val longitude: Double = 0.0,
    val speed: Double = 0.0,
    val altitude: Double = 0.0,
    // Computed
    val accelMagnitude: Double = 0.0,
    val source: String = "sensor", // "sensor", "manual", "import"
    // Manual annotation / context fields
    val vehicleType: String = "",
    val roadCondition: String = "",
    val observedAnomalyType: String = "",
    val notes: String = "",
    // ML outputs
    val clusterId: Int = -1,
    val anomalyScore: Double = -1.0,
    val label: String = ""
)
