package com.avyakta.sensorml.ml

import android.content.Context
import android.content.Intent
import androidx.core.content.FileProvider
import com.avyakta.sensorml.data.model.AnomalyEvent
import com.avyakta.sensorml.data.model.RecordingSession
import com.avyakta.sensorml.data.model.SensorReading
import com.avyakta.sensorml.data.model.TrainedModelMetadata
import java.io.File
import java.io.FileOutputStream
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream

class SessionExporter(private val context: Context) {

    fun exportReadingsCsv(
        sessionId: String,
        readings: List<SensorReading>,
        session: RecordingSession? = null
    ): File {
        val dir = File(context.filesDir, "exports").apply { mkdirs() }
        val safeId = sessionId.replace(Regex("[^a-zA-Z0-9._-]"), "_")
        val file = File(dir, "avyakta_${safeId}.csv")

        file.bufferedWriter().use { w ->
            if (session != null) {
                w.appendLine("# Avyakta Session Export")
                w.appendLine("# SessionId: ${session.sessionId}, Vehicle: ${session.vehicleType}, Device: ${session.deviceModel}, AchievedHz: ${"%.2f".format(session.achievedRateHz)}")
            }
            w.appendLine("timestamp_ms,monotonic_ns,session_id,source,ax,ay,az,lax,lay,laz,gx,gy,gz,mx,my,mz,latitude,longitude,speed_ms,altitude_m,accel_mag,vehicle_type,road_condition,observed_anomaly,cluster_id,iforest_score,notes")
            for (r in readings) {
                val safeNotes = r.notes.replace(",", ";").replace("\n", " ")
                w.appendLine(
                    "${r.timestamp},${r.elapsedRealtimeNanos},${r.sessionId},${r.source}," +
                        "${r.ax},${r.ay},${r.az},${r.lax},${r.lay},${r.laz}," +
                        "${r.gx},${r.gy},${r.gz},${r.mx},${r.my},${r.mz}," +
                        "${r.latitude},${r.longitude},${r.speed},${r.altitude},${r.accelMagnitude}," +
                        "${r.vehicleType},${r.roadCondition},${r.observedAnomalyType},${r.clusterId},${r.anomalyScore},\"$safeNotes\""
                )
            }
        }
        return file
    }

    fun exportAnomaliesCsv(anomalies: List<AnomalyEvent>): File {
        val dir = File(context.filesDir, "exports").apply { mkdirs() }
        val file = File(dir, "avyakta_anomalies_${System.currentTimeMillis()}.csv")
        file.bufferedWriter().use { w ->
            w.appendLine("session_id,model_id,window_start_ms,window_end_ms,iforest_score,lof_score,is_anomaly,severity,heuristic_type,contributing_features,rms,std_dev,variance,peak_accel,peak_to_peak,signal_energy,skewness,kurtosis,latitude,longitude,speed_ms")
            for (a in anomalies) {
                val feat = a.contributingFeatures.replace(",", ";")
                w.appendLine(
                    "${a.sessionId},${a.modelId},${a.windowStartMs},${a.windowEndMs}," +
                        "${a.iforestScore},${a.lofScore},${a.isAnomaly},${a.severity},\"${a.heuristicType}\",\"$feat\"," +
                        "${a.rms},${a.stdDev},${a.variance},${a.peakAccel},${a.peakToPeak},${a.signalEnergy},${a.skewness},${a.kurtosis}," +
                        "${a.latitude},${a.longitude},${a.speed}"
                )
            }
        }
        return file
    }

    fun exportSessionZip(
        sessionId: String,
        readings: List<SensorReading>,
        anomalies: List<AnomalyEvent>,
        session: RecordingSession?
    ): File {
        val dir = File(context.filesDir, "exports").apply { mkdirs() }
        val safeId = sessionId.replace(Regex("[^a-zA-Z0-9._-]"), "_")
        val zipFile = File(dir, "avyakta_${safeId}_bundle.zip")

        val readingsCsv = exportReadingsCsv(sessionId, readings, session)
        val anomaliesCsv = exportAnomaliesCsv(anomalies.filter { it.sessionId == sessionId })

        ZipOutputStream(FileOutputStream(zipFile)).use { zos ->
            listOf(
                readingsCsv to "readings.csv",
                anomaliesCsv to "anomalies.csv"
            ).forEach { (src, entryName) ->
                zos.putNextEntry(ZipEntry(entryName))
                src.inputStream().use { it.copyTo(zos) }
                zos.closeEntry()
            }
        }
        return zipFile
    }

    fun exportExperimentReportJson(
        session: RecordingSession?,
        model: TrainedModelMetadata?,
        events: List<AnomalyEvent>,
        processingLatencyMs: Long
    ): File {
        val dir = File(context.filesDir, "exports").apply { mkdirs() }
        val sid = (session?.sessionId ?: "all_sessions").replace(Regex("[^a-zA-Z0-9._-]"), "_")
        val file = File(dir, "avyakta_experiment_${sid}_${System.currentTimeMillis()}.json")
        val sb = StringBuilder()
        sb.append("{\n")
        sb.append("  \"sessionId\": \"${session?.sessionId ?: "all_sessions"}\",\n")
        sb.append("  \"modelId\": \"${model?.modelId ?: "none"}\",\n")
        sb.append("  \"modelVersion\": \"${model?.datasetVersion ?: "unknown"}\",\n")
        sb.append("  \"featureSchemaVersion\": \"${model?.schemaVersion ?: "v1_10d"}\",\n")
        sb.append("  \"adaptationMode\": \"${model?.adaptationMode ?: "unknown"}\",\n")
        sb.append("  \"samplingRateHz\": ${session?.achievedRateHz ?: 20.0},\n")
        sb.append("  \"windowSize\": ${model?.windowSizeSamples ?: 40},\n")
        sb.append("  \"stepSize\": ${model?.stepSizeSamples ?: 20},\n")
        sb.append("  \"detectionThreshold\": ${model?.anomalyThreshold ?: 0.72},\n")
        sb.append("  \"processingLatencyMs\": $processingLatencyMs,\n")
        sb.append("  \"modelConfiguration\": {\"nTrees\": ${model?.nTrees ?: 0}, \"subSampleSize\": ${model?.subSampleSize ?: 0}},\n")
        sb.append("  \"windowResults\": [\n")
        events.forEachIndexed { idx, e ->
            sb.append("    {\"timestampMs\": ${e.windowStartMs}, \"iforestScore\": ${e.iforestScore}, \"lofScore\": ${e.lofScore}, \"consensusScore\": ${e.consensusScore}, \"prediction\": ${e.isAnomaly}, \"heuristicType\": \"${e.heuristicType}\"}")
            if (idx < events.lastIndex) sb.append(",")
            sb.append("\n")
        }
        sb.append("  ]\n}\n")
        file.writeText(sb.toString())
        return file
    }

    fun shareFile(file: File, mimeType: String) {
        val uri = FileProvider.getUriForFile(context, "${context.packageName}.fileprovider", file)
        val intent = Intent(Intent.ACTION_SEND).apply {
            type = mimeType
            putExtra(Intent.EXTRA_STREAM, uri)
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION or Intent.FLAG_ACTIVITY_NEW_TASK)
        }
        context.startActivity(Intent.createChooser(intent, "Export ${file.name}").addFlags(Intent.FLAG_ACTIVITY_NEW_TASK))
    }
}
