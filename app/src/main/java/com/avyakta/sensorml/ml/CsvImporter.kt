package com.avyakta.sensorml.ml

import android.content.Context
import android.net.Uri
import com.avyakta.sensorml.data.model.SensorReading
import java.io.BufferedReader
import java.io.InputStreamReader
import java.util.UUID

data class CsvImportResult(
    val readings: List<SensorReading>,
    val errors: List<String>,
    val totalRows: Int,
    val successCount: Int
)

class CsvImporter {

    companion object {
        // Known column mappings
        private val ACCEL_X_COLS = setOf("ax", "accel_x", "accelerometer_x", "x", "acc_x", "ax(g)")
        private val ACCEL_Y_COLS = setOf("ay", "accel_y", "accelerometer_y", "y", "acc_y", "ay(g)")
        private val ACCEL_Z_COLS = setOf("az", "accel_z", "accelerometer_z", "z", "acc_z", "az(g)")
        private val GYRO_X_COLS = setOf("gx", "gyro_x", "gyroscope_x", "wx")
        private val GYRO_Y_COLS = setOf("gy", "gyro_y", "gyroscope_y", "wy")
        private val GYRO_Z_COLS = setOf("gz", "gyro_z", "gyroscope_z", "wz")
        private val LAT_COLS = setOf("latitude", "lat", "gps_lat")
        private val LON_COLS = setOf("longitude", "lon", "lng", "gps_lon")
        private val SPEED_COLS = setOf("speed", "speed (m/s)", "speed(m/s)", "velocity")
        private val ALT_COLS = setOf("altitude", "altitude (m)", "altitude(m)", "alt", "elevation")
        private val TIME_COLS = setOf("time", "timestamp", "t", "time(s)")
    }

    fun importFromUri(context: Context, uri: Uri, sessionId: String = UUID.randomUUID().toString()): CsvImportResult {
        val errors = mutableListOf<String>()
        val readings = mutableListOf<SensorReading>()
        var totalRows = 0

        try {
            val inputStream = context.contentResolver.openInputStream(uri)
                ?: return CsvImportResult(emptyList(), listOf("Cannot open file"), 0, 0)

            val reader = BufferedReader(InputStreamReader(inputStream))
            var headerLine: String? = null
            while (reader.readLine()?.also { headerLine = it } != null) {
                if (headerLine!!.isNotBlank()) break
            }
            if (headerLine.isNullOrBlank()) {
                return CsvImportResult(emptyList(), listOf("Empty file"), 0, 0)
            }

            // Parse header
            val headers = headerLine!!.split(",").map { it.trim().lowercase().trim('\r', '\n', '"') }
            val colMap = buildColumnMap(headers)

            var lineNum = 2
            reader.forEachLine { line ->
                totalRows++
                val trimmed = line.trim()
                if (trimmed.isEmpty() || trimmed.startsWith("//") || trimmed.startsWith("#")) {
                    lineNum++
                    return@forEachLine
                }
                try {
                    val cols = trimmed.split(",").map { it.trim().trim('"') }
                    val reading = parseRow(cols, colMap, sessionId)
                    if (reading != null) readings.add(reading)
                    else errors.add("Row $lineNum: could not parse")
                } catch (e: Exception) {
                    errors.add("Row $lineNum: ${e.message}")
                }
                lineNum++
            }
            reader.close()
        } catch (e: Exception) {
            errors.add("File error: ${e.message}")
        }

        return CsvImportResult(
            readings = readings,
            errors = errors,
            totalRows = totalRows,
            successCount = readings.size
        )
    }

    fun importFromString(csvContent: String, sessionId: String = UUID.randomUUID().toString()): CsvImportResult {
        val errors = mutableListOf<String>()
        val readings = mutableListOf<SensorReading>()
        val lines = csvContent.lines().filter { it.isNotBlank() }
        if (lines.isEmpty()) return CsvImportResult(emptyList(), listOf("Empty content"), 0, 0)

        val headers = lines[0].split(",").map { it.trim().lowercase().trim('\r', '\n', '"') }
        val colMap = buildColumnMap(headers)

        lines.drop(1).forEachIndexed { idx, line ->
            try {
                val cols = line.split(",").map { it.trim().trim('"') }
                val reading = parseRow(cols, colMap, sessionId)
                if (reading != null) readings.add(reading)
                else errors.add("Row ${idx+2}: could not parse")
            } catch (e: Exception) {
                errors.add("Row ${idx+2}: ${e.message}")
            }
        }

        return CsvImportResult(
            readings = readings,
            errors = errors,
            totalRows = lines.size - 1,
            successCount = readings.size
        )
    }

    private fun buildColumnMap(headers: List<String>): Map<String, Int> {
        val map = mutableMapOf<String, Int>()
        headers.forEachIndexed { i, h ->
            when {
                h in ACCEL_X_COLS -> map["ax"] = i
                h in ACCEL_Y_COLS -> map["ay"] = i
                h in ACCEL_Z_COLS -> map["az"] = i
                h in GYRO_X_COLS -> map["gx"] = i
                h in GYRO_Y_COLS -> map["gy"] = i
                h in GYRO_Z_COLS -> map["gz"] = i
                h in LAT_COLS -> map["lat"] = i
                h in LON_COLS -> map["lon"] = i
                h in SPEED_COLS -> map["speed"] = i
                h in ALT_COLS -> map["alt"] = i
                h in TIME_COLS -> map["time"] = i
            }
        }
        return map
    }

    private fun parseRow(cols: List<String>, colMap: Map<String, Int>, sessionId: String): SensorReading? {
        fun getDouble(key: String): Double {
            val idx = colMap[key] ?: return 0.0
            return if (idx < cols.size) cols[idx].toDoubleOrNull() ?: 0.0 else 0.0
        }
        // Need at least one of ax/ay/az to be a valid reading
        val ax = getDouble("ax")
        val ay = getDouble("ay")
        val az = getDouble("az")
        val gx = getDouble("gx")
        val gy = getDouble("gy")
        val gz = getDouble("gz")
        val lat = getDouble("lat")
        val lon = getDouble("lon")
        val speed = getDouble("speed")
        val alt = getDouble("alt")

        val magnitude = Math.sqrt(ax*ax + ay*ay + az*az)

        val ts = colMap["time"]?.let { i ->
            if (i < cols.size) (cols[i].toDoubleOrNull()?.times(1000))?.toLong() ?: System.currentTimeMillis()
            else System.currentTimeMillis()
        } ?: System.currentTimeMillis()

        return SensorReading(
            timestamp = ts,
            sessionId = sessionId,
            ax = ax, ay = ay, az = az,
            gx = gx, gy = gy, gz = gz,
            latitude = lat, longitude = lon,
            speed = speed, altitude = alt,
            accelMagnitude = magnitude,
            source = "import"
        )
    }
}
