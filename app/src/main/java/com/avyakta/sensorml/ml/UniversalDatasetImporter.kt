package com.avyakta.sensorml.ml

import android.content.Context
import android.net.Uri
import android.provider.OpenableColumns
import com.avyakta.sensorml.data.model.SensorReading
import org.json.JSONArray
import org.json.JSONObject
import java.io.BufferedReader
import java.io.File
import java.io.FileOutputStream
import java.io.InputStream
import java.io.InputStreamReader
import java.util.zip.ZipInputStream
import kotlin.math.sqrt

data class DiscoveredSchema(
    val fileName: String,
    val format: String, // CSV, TXT, JSON, ZIP
    val columns: List<String>,
    val autoMapping: Map<String, String>, // standardField -> sourceColumnName
    val previewRows: List<List<String>>,
    val preservedFilePath: String
)

data class UniversalImportResult(
    val readings: List<SensorReading>,
    val errors: List<String>,
    val totalRows: Int,
    val successCount: Int,
    val sessionId: String,
    val preservedFilePath: String,
    val detectedColumns: List<String>
)

/**
 * Dynamic Dataset Importer supporting CSV, TXT, JSON, and ZIP (including nested folders)
 * with automatic schema discovery, manual column mapping, Zip Slip security protection,
 * and original file preservation.
 */
class UniversalDatasetImporter {

    companion object {
        val STANDARD_FIELDS = listOf(
            "time", "ax", "ay", "az", "gx", "gy", "gz",
            "mx", "my", "mz", "lat", "lon", "speed", "altitude", "label"
        )

        private val FIELD_ALIASES = mapOf(
            "time" to setOf("time", "timestamp", "t", "time(s)", "time_s", "epoch", "ms", "elapsed"),
            "ax" to setOf("ax", "accel_x", "accelerometer_x", "acc_x", "ax(g)", "accx", "x"),
            "ay" to setOf("ay", "accel_y", "accelerometer_y", "acc_y", "ay(g)", "accy", "y"),
            "az" to setOf("az", "accel_z", "accelerometer_z", "acc_z", "az(g)", "accz", "z"),
            "gx" to setOf("gx", "gyro_x", "gyroscope_x", "gyrox", "wx"),
            "gy" to setOf("gy", "gyro_y", "gyroscope_y", "gyroy", "wy"),
            "gz" to setOf("gz", "gyro_z", "gyroscope_z", "gyroz", "wz"),
            "mx" to setOf("mx", "mag_x", "magnetometer_x", "magx"),
            "my" to setOf("my", "mag_y", "magnetometer_y", "magy"),
            "mz" to setOf("mz", "mag_z", "magnetometer_z", "magz"),
            "lat" to setOf("latitude", "lat", "gps_lat", "gps_latitude"),
            "lon" to setOf("longitude", "lon", "lng", "gps_lon", "gps_longitude"),
            "speed" to setOf("speed", "speed (m/s)", "speed(m/s)", "velocity", "vel", "spd"),
            "altitude" to setOf("altitude", "altitude (m)", "altitude(m)", "alt", "elevation"),
            "label" to setOf("label", "tag", "road_feature", "anomaly", "class", "category")
        )
    }

    fun getFileName(context: Context, uri: Uri): String {
        var name = "dataset_${System.currentTimeMillis()}.csv"
        context.contentResolver.query(uri, null, null, null, null)?.use { cursor ->
            if (cursor.moveToFirst()) {
                val idx = cursor.getColumnIndex(OpenableColumns.DISPLAY_NAME)
                if (idx >= 0) {
                    name = cursor.getString(idx) ?: name
                }
            }
        }
        return name
    }

    /**
     * Copies the uploaded file to app-private storage (preserving original upload) and discovers its schema.
     */
    fun preserveAndInspectSchema(context: Context, uri: Uri): DiscoveredSchema {
        val fileName = getFileName(context, uri)
        val importsDir = File(context.filesDir, "imports").apply { mkdirs() }
        val safeName = fileName.replace(Regex("[^a-zA-Z0-9._-]"), "_")
        val preserved = File(importsDir, "${System.currentTimeMillis()}_$safeName")

        context.contentResolver.openInputStream(uri)?.use { input ->
            FileOutputStream(preserved).use { out -> input.copyTo(out) }
        } ?: throw IllegalStateException("Cannot open selected file")

        return inspectLocalFile(preserved, fileName)
    }

    fun inspectLocalFile(file: File, displayName: String = file.name): DiscoveredSchema {
        val lower = displayName.lowercase()
        return when {
            lower.endsWith(".zip") -> inspectZipSchema(file, displayName)
            lower.endsWith(".json") -> inspectJsonSchema(file, displayName)
            else -> inspectDelimitedSchema(file, displayName, if (lower.endsWith(".txt")) "TXT" else "CSV")
        }
    }

    private fun inspectDelimitedSchema(file: File, displayName: String, format: String): DiscoveredSchema {
        val lines = file.bufferedReader().use { r ->
            generateSequence { r.readLine() }
                .map { it.trim() }
                .filter { it.isNotEmpty() && !it.startsWith("#") && !it.startsWith("//") }
                .take(6)
                .toList()
        }
        if (lines.isEmpty()) {
            return DiscoveredSchema(displayName, format, emptyList(), emptyMap(), emptyList(), file.absolutePath)
        }

        val delimiter = detectDelimiter(lines[0])
        val headers = splitLine(lines[0], delimiter)
        val autoMap = autoDiscoverMapping(headers)
        val preview = lines.drop(1).map { splitLine(it, delimiter) }

        return DiscoveredSchema(displayName, format, headers, autoMap, preview, file.absolutePath)
    }

    private fun inspectJsonSchema(file: File, displayName: String): DiscoveredSchema {
        val content = file.readText().trim()
        val array = extractJsonArray(content)
        val cols = mutableSetOf<String>()
        val preview = mutableListOf<List<String>>()

        val count = minOf(array.length(), 5)
        for (i in 0 until count) {
            val obj = array.optJSONObject(i) ?: continue
            val keys = obj.keys().asSequence().toList()
            cols.addAll(keys)
        }
        val colList = cols.toList()
        for (i in 0 until count) {
            val obj = array.optJSONObject(i) ?: continue
            preview.add(colList.map { obj.opt(it)?.toString() ?: "" })
        }
        return DiscoveredSchema(
            fileName = displayName,
            format = "JSON",
            columns = colList,
            autoMapping = autoDiscoverMapping(colList),
            previewRows = preview,
            preservedFilePath = file.absolutePath
        )
    }

    private fun inspectZipSchema(file: File, displayName: String): DiscoveredSchema {
        val extractDir = File(file.parentFile, "unzip_${System.currentTimeMillis()}").apply { mkdirs() }
        val dataFiles = extractZipSecurely(file, extractDir)
        val firstSupported = dataFiles.firstOrNull {
            val n = it.name.lowercase()
            n.endsWith(".csv") || n.endsWith(".txt") || n.endsWith(".json")
        }
        return if (firstSupported != null) {
            val inner = inspectLocalFile(firstSupported, firstSupported.name)
            inner.copy(
                fileName = "$displayName (${dataFiles.size} files)",
                format = "ZIP",
                preservedFilePath = file.absolutePath
            )
        } else {
            DiscoveredSchema(displayName, "ZIP", emptyList(), emptyMap(), emptyList(), file.absolutePath)
        }
    }

    fun importPreservedFile(
        file: File,
        format: String,
        columnMapping: Map<String, String>?, // standardField -> sourceColumnName
        sessionId: String = "import_${System.currentTimeMillis()}"
    ): UniversalImportResult {
        val lower = file.name.lowercase()
        return when {
            format.equals("ZIP", true) || lower.endsWith(".zip") ->
                importZipFile(file, columnMapping, sessionId)
            format.equals("JSON", true) || lower.endsWith(".json") ->
                importJsonFile(file, columnMapping, sessionId)
            else ->
                importDelimitedFile(file, columnMapping, sessionId)
        }
    }

    fun importStreamDirect(
        inputStream: InputStream,
        fileName: String,
        sessionId: String = "import_${System.currentTimeMillis()}"
    ): UniversalImportResult {
        val content = inputStream.bufferedReader().use { it.readText() }
        return importDelimitedString(content, null, sessionId, fileName)
    }

    private fun importZipFile(
        zipFile: File,
        columnMapping: Map<String, String>?,
        sessionId: String
    ): UniversalImportResult {
        val extractDir = File(zipFile.parentFile, "extract_${System.currentTimeMillis()}").apply { mkdirs() }
        val extractedFiles = extractZipSecurely(zipFile, extractDir)

        val allReadings = mutableListOf<SensorReading>()
        val allErrors = mutableListOf<String>()
        var totalRows = 0
        val cols = mutableSetOf<String>()

        for (f in extractedFiles) {
            val n = f.name.lowercase()
            val res = when {
                n.endsWith(".json") -> importJsonFile(f, columnMapping, sessionId)
                n.endsWith(".csv") || n.endsWith(".txt") -> importDelimitedFile(f, columnMapping, sessionId)
                else -> continue
            }
            allReadings.addAll(res.readings)
            allErrors.addAll(res.errors)
            totalRows += res.totalRows
            cols.addAll(res.detectedColumns)
        }

        return UniversalImportResult(
            readings = allReadings,
            errors = allErrors,
            totalRows = totalRows,
            successCount = allReadings.size,
            sessionId = sessionId,
            preservedFilePath = zipFile.absolutePath,
            detectedColumns = cols.toList()
        )
    }

    /**
     * Securely extracts ZIP entries preventing Zip Slip path traversal and bounding total uncompressed size.
     */
    private fun extractZipSecurely(zipFile: File, targetDir: File): List<File> {
        val canonicalTarget = targetDir.canonicalPath
        val extracted = mutableListOf<File>()
        var totalBytes = 0L
        val maxBytes = 64L * 1024L * 1024L // 64 MB safety cap

        ZipInputStream(zipFile.inputStream().buffered()).use { zis ->
            var entry = zis.nextEntry
            while (entry != null) {
                val outFile = File(targetDir, entry.name)
                if (!outFile.canonicalPath.startsWith(canonicalTarget + File.separator)) {
                    throw SecurityException("Blocked unsafe ZIP entry path: ${entry.name}")
                }
                if (entry.isDirectory) {
                    outFile.mkdirs()
                } else {
                    outFile.parentFile?.mkdirs()
                    FileOutputStream(outFile).use { fos ->
                        val buffer = ByteArray(8192)
                        var len: Int
                        while (zis.read(buffer).also { len = it } > 0) {
                            totalBytes += len
                            if (totalBytes > maxBytes) {
                                throw SecurityException("ZIP exceeds 64MB decompression safety limit")
                            }
                            fos.write(buffer, 0, len)
                        }
                    }
                    extracted.add(outFile)
                }
                zis.closeEntry()
                entry = zis.nextEntry
            }
        }
        return extracted
    }

    private fun importJsonFile(
        file: File,
        columnMapping: Map<String, String>?,
        sessionId: String
    ): UniversalImportResult {
        val errors = mutableListOf<String>()
        val readings = mutableListOf<SensorReading>()
        val detectedCols = mutableSetOf<String>()
        val baseTime = System.currentTimeMillis()

        try {
            val array = extractJsonArray(file.readText().trim())
            val firstKeys = if (array.length() > 0) {
                array.optJSONObject(0)?.keys()?.asSequence()?.toList() ?: emptyList()
            } else emptyList()
            detectedCols.addAll(firstKeys)
            val mapping = columnMapping ?: autoDiscoverMapping(firstKeys)

            for (i in 0 until array.length()) {
                val obj = array.optJSONObject(i)
                if (obj == null) {
                    errors.add("Item $i is not a JSON object")
                    continue
                }
                fun getD(stdKey: String, default: Double = 0.0): Double {
                    val col = mapping[stdKey] ?: return default
                    val raw = obj.opt(col) ?: return default
                    return when (raw) {
                        is Number -> raw.toDouble()
                        is String -> raw.toDoubleOrNull() ?: default
                        else -> default
                    }
                }

                var ax = getD("ax")
                var ay = getD("ay")
                var az = getD("az")
                val gx = getD("gx")
                val gy = getD("gy")
                val gz = getD("gz")
                val mx = getD("mx")
                val my = getD("my")
                val mz = getD("mz")
                val lat = getD("lat")
                val lon = getD("lon")
                val speed = getD("speed")
                val alt = getD("altitude")
                val rawTime = getD("time", -1.0)
                val ts = resolveTimestamp(rawTime, baseTime, i)
                val lblCol = mapping["label"]
                val lbl = if (lblCol != null) obj.opt(lblCol)?.toString()?.trim()?.trimEnd('+') ?: "" else ""

                readings.add(
                    SensorReading(
                        timestamp = ts,
                        sessionId = sessionId,
                        ax = ax, ay = ay, az = az,
                        gx = gx, gy = gy, gz = gz,
                        mx = mx, my = my, mz = mz,
                        latitude = lat, longitude = lon,
                        speed = speed, altitude = alt,
                        accelMagnitude = sqrt(ax * ax + ay * ay + az * az),
                        source = "import",
                        label = lbl
                    )
                )
            }
        } catch (e: Exception) {
            errors.add("JSON parse error: ${e.message}")
        }

        return UniversalImportResult(
            readings = readings,
            errors = errors,
            totalRows = readings.size + errors.size,
            successCount = readings.size,
            sessionId = sessionId,
            preservedFilePath = file.absolutePath,
            detectedColumns = detectedCols.toList()
        )
    }

    private fun importDelimitedFile(
        file: File,
        columnMapping: Map<String, String>?,
        sessionId: String
    ): UniversalImportResult {
        return importDelimitedString(file.readText(), columnMapping, sessionId, file.absolutePath)
    }

    fun importDelimitedString(
        content: String,
        columnMapping: Map<String, String>?,
        sessionId: String,
        preservedPath: String = ""
    ): UniversalImportResult {
        val errors = mutableListOf<String>()
        val readings = mutableListOf<SensorReading>()
        val lines = content.lines()
            .map { it.trim() }
            .filter { it.isNotEmpty() && !it.startsWith("#") && !it.startsWith("//") }

        if (lines.isEmpty()) {
            return UniversalImportResult(emptyList(), listOf("Empty dataset"), 0, 0, sessionId, preservedPath, emptyList())
        }

        val delimiter = detectDelimiter(lines[0])
        val firstRowCols = splitLine(lines[0], delimiter)
        val isHeaderlessMendeley = firstRowCols.size >= 3 &&
            firstRowCols[0].toDoubleOrNull() != null &&
            firstRowCols[1].toDoubleOrNull() != null

        val headers = if (isHeaderlessMendeley) {
            listOf("ax", "ay", "az", "time", "label").take(firstRowCols.size)
        } else {
            firstRowCols
        }
        val mapping = columnMapping ?: autoDiscoverMapping(headers)
        val indexMap = mapping.mapValues { (_, colName) ->
            headers.indexOfFirst { it.equals(colName, ignoreCase = true) }
        }.filterValues { it >= 0 }

        val dataLines = if (isHeaderlessMendeley) lines else lines.drop(1)
        val baseTime = System.currentTimeMillis()
        dataLines.forEachIndexed { idx, line ->
            try {
                val cols = splitLine(line, delimiter)
                if (cols.isEmpty()) return@forEachIndexed

                fun getD(stdKey: String, default: Double = 0.0): Double {
                    val colIdx = indexMap[stdKey] ?: return default
                    return if (colIdx < cols.size) cols[colIdx].toDoubleOrNull() ?: default else default
                }

                var ax = getD("ax")
                var ay = getD("ay")
                var az = getD("az")
                // Headerless Mendeley ACC/LACC traces store m/s^2; convert to g
                if (isHeaderlessMendeley) {
                    ax /= 9.80665
                    ay /= 9.80665
                    az /= 9.80665
                }
                val gx = getD("gx")
                val gy = getD("gy")
                val gz = getD("gz")
                val mx = getD("mx")
                val my = getD("my")
                val mz = getD("mz")
                val lat = getD("lat")
                val lon = getD("lon")
                val speed = getD("speed")
                val alt = getD("altitude")
                val rawTime = getD("time", -1.0)
                val ts = resolveTimestamp(rawTime, baseTime, idx)
                val lblIdx = indexMap["label"]
                val lbl = if (lblIdx != null && lblIdx < cols.size) cols[lblIdx].trim().trimEnd('+') else ""

                readings.add(
                    SensorReading(
                        timestamp = ts,
                        sessionId = sessionId,
                        ax = ax, ay = ay, az = az,
                        gx = gx, gy = gy, gz = gz,
                        mx = mx, my = my, mz = mz,
                        latitude = lat, longitude = lon,
                        speed = speed, altitude = alt,
                        accelMagnitude = sqrt(ax * ax + ay * ay + az * az),
                        source = "import",
                        label = lbl
                    )
                )
            } catch (e: Exception) {
                errors.add("Row ${idx + 2}: ${e.message}")
            }
        }

        return UniversalImportResult(
            readings = readings,
            errors = errors,
            totalRows = dataLines.size,
            successCount = readings.size,
            sessionId = sessionId,
            preservedFilePath = preservedPath,
            detectedColumns = headers
        )
    }

    private fun extractJsonArray(trimmed: String): JSONArray {
        return when {
            trimmed.startsWith("[") -> JSONArray(trimmed)
            trimmed.startsWith("{") -> {
                val obj = JSONObject(trimmed)
                obj.optJSONArray("data")
                    ?: obj.optJSONArray("readings")
                    ?: obj.optJSONArray("samples")
                    ?: obj.optJSONArray("records")
                    ?: JSONArray().put(obj)
            }
            else -> {
                // JSONL support: one JSON object per line
                val arr = JSONArray()
                trimmed.lines().filter { it.isNotBlank() }.forEach { line ->
                    arr.put(JSONObject(line))
                }
                arr
            }
        }
    }

    fun autoDiscoverMapping(headers: List<String>): Map<String, String> {
        val mapping = mutableMapOf<String, String>()
        for (h in headers) {
            val norm = h.trim().lowercase().trim('"')
            for ((stdKey, aliases) in FIELD_ALIASES) {
                if (stdKey !in mapping && norm in aliases) {
                    mapping[stdKey] = h
                    break
                }
            }
        }
        // Fallback partial substring matching for non-standard headers
        for (h in headers) {
            val norm = h.trim().lowercase()
            if ("ax" !in mapping && (norm.contains("accel") && norm.contains("x"))) mapping["ax"] = h
            if ("ay" !in mapping && (norm.contains("accel") && norm.contains("y"))) mapping["ay"] = h
            if ("az" !in mapping && (norm.contains("accel") && norm.contains("z"))) mapping["az"] = h
            if ("lat" !in mapping && norm.contains("lat")) mapping["lat"] = h
            if ("lon" !in mapping && (norm.contains("lon") || norm.contains("lng"))) mapping["lon"] = h
            if ("speed" !in mapping && (norm.contains("speed") || norm.contains("vel"))) mapping["speed"] = h
            if ("altitude" !in mapping && norm.contains("alt")) mapping["altitude"] = h
        }
        return mapping
    }

    private fun detectDelimiter(headerLine: String): Char {
        val commaCount = headerLine.count { it == ',' }
        val tabCount = headerLine.count { it == '\t' }
        val semiCount = headerLine.count { it == ';' }
        return when {
            tabCount >= commaCount && tabCount >= semiCount && tabCount > 0 -> '\t'
            semiCount > commaCount && semiCount > 0 -> ';'
            commaCount > 0 -> ','
            else -> ' '
        }
    }

    private fun splitLine(line: String, delimiter: Char): List<String> {
        return if (delimiter == ' ') {
            line.trim().split(Regex("\\s+")).map { it.trim('"') }
        } else {
            line.split(delimiter).map { it.trim().trim('"') }.let { list ->
                if (list.isNotEmpty() && list.last().isEmpty()) list.dropLast(1) else list
            }
        }
    }

    private fun resolveTimestamp(rawTime: Double, baseTimeMs: Long, rowIndex: Int): Long {
        if (rawTime < 0.0) return baseTimeMs + rowIndex * 100L
        return when {
            rawTime > 1e12 -> rawTime.toLong()          // Already ms
            rawTime > 1e9 -> (rawTime * 1000.0).toLong() // Unix seconds
            else -> baseTimeMs + (rawTime * 1000.0).toLong() // Relative seconds (e.g. 0.096207)
        }
    }
}
