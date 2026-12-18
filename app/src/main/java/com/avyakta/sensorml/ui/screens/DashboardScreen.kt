package com.avyakta.sensorml.ui.screens

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.*
import androidx.compose.material3.*
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.avyakta.sensorml.ui.theme.*
import com.avyakta.sensorml.ui.viewmodel.SensorUiState
import java.text.SimpleDateFormat
import java.util.*

@Composable
fun DashboardScreen(
    uiState: SensorUiState,
    onNavigateToManual: () -> Unit,
    onNavigateToRecord: () -> Unit,
    onNavigateToImport: () -> Unit,
    onNavigateToML: () -> Unit,
    onNavigateToAnomalyResults: () -> Unit,
    onNavigateToData: () -> Unit
) {
    val anomalyCount = uiState.flaggedAnomalies.size
    val sessionCount = maxOf(uiState.sessions.size, uiState.sessionIds.size)

    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(Background)
            .verticalScroll(rememberScrollState())
            .padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(16.dp)
    ) {
        // Branding Header
        Row(verticalAlignment = Alignment.CenterVertically) {
            Box(
                modifier = Modifier
                    .size(44.dp)
                    .clip(RoundedCornerShape(12.dp))
                    .background(PrimaryContainer),
                contentAlignment = Alignment.Center
            ) {
                Icon(Icons.Default.Sensors, contentDescription = null, tint = Secondary, modifier = Modifier.size(26.dp))
            }
            Spacer(Modifier.width(12.dp))
            Column(modifier = Modifier.weight(1f)) {
                Text(
                    "AVYAKTA",
                    style = MaterialTheme.typography.headlineMedium,
                    color = OnBackground,
                    fontWeight = FontWeight.ExtraBold
                )
                Text(
                    "Intelligent Road Anomaly Detection",
                    style = MaterialTheme.typography.bodySmall,
                    color = OnSurfaceVariant
                )
            }
            val statusColor = when {
                uiState.isRecording && !uiState.isPaused -> Error
                uiState.isRecording && uiState.isPaused -> ChartYellow
                else -> ChartGreen
            }
            val statusText = when {
                uiState.isRecording && !uiState.isPaused -> "REC"
                uiState.isRecording && uiState.isPaused -> "PAUSED"
                else -> "READY"
            }
            Surface(
                color = statusColor.copy(alpha = 0.16f),
                shape = RoundedCornerShape(20.dp),
                border = BorderStroke(1.dp, statusColor.copy(alpha = 0.5f))
            ) {
                Row(
                    modifier = Modifier.padding(horizontal = 10.dp, vertical = 5.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Box(modifier = Modifier.size(8.dp).clip(CircleShape).background(statusColor))
                    Spacer(Modifier.width(5.dp))
                    Text(statusText, style = MaterialTheme.typography.labelSmall, color = statusColor, fontWeight = FontWeight.Bold)
                }
            }
        }

        // Core Metrics Grid
        Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            StatBlock("Sessions", "$sessionCount", Icons.Default.FolderOpen, Secondary, Modifier.weight(1f).clickable { onNavigateToData() })
            StatBlock("Observations", "${uiState.totalCount}", Icons.Default.Timeline, Primary, Modifier.weight(1f).clickable { onNavigateToData() })
            StatBlock("ML Anomalies", "$anomalyCount", Icons.Default.WarningAmber, Tertiary, Modifier.weight(1f).clickable { onNavigateToAnomalyResults() })
        }

        // Two Prominent Data Acquisition Modes
        Text("Data Acquisition Modes", style = MaterialTheme.typography.titleSmall, color = OnSurfaceVariant)
        Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(10.dp)) {
            ModeCard(
                badge = "MODE A",
                title = "Quick Field Report",
                subtitle = "3-tap road condition log or bulk CSV/file import",
                icon = Icons.Default.EditNote,
                accent = Secondary,
                modifier = Modifier.weight(1f),
                onClick = onNavigateToManual
            )
            ModeCard(
                badge = "MODE B",
                title = "Auto Sensor Record",
                subtitle = if (uiState.isRecording) "Recording active (${uiState.liveObservationCount} pts)" else "Accel, Gyro, Mag, GPS foreground stream",
                icon = Icons.Default.FiberManualRecord,
                accent = Primary,
                modifier = Modifier.weight(1f),
                onClick = onNavigateToRecord
            )
        }

        // Live Telemetry Strip when recording
        if (uiState.isRecording) {
            Card(
                modifier = Modifier.fillMaxWidth().clickable { onNavigateToRecord() },
                colors = CardDefaults.cardColors(containerColor = SurfaceVariant),
                border = BorderStroke(1.dp, (if (uiState.isPaused) ChartYellow else Error).copy(alpha = 0.6f)),
                shape = RoundedCornerShape(14.dp)
            ) {
                Column(modifier = Modifier.padding(14.dp)) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Text(
                            if (uiState.isPaused) "RECORDING PAUSED" else "LIVE TELEMETRY",
                            style = MaterialTheme.typography.labelMedium,
                            color = if (uiState.isPaused) ChartYellow else Error,
                            fontWeight = FontWeight.Bold
                        )
                        Spacer(Modifier.weight(1f))
                        Text(
                            "${uiState.liveObservationCount} obs • ${"%.1f".format(uiState.achievedRateHz)} Hz",
                            style = MaterialTheme.typography.labelSmall,
                            color = Secondary
                        )
                    }
                    Spacer(Modifier.height(8.dp))
                    Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                        MiniStat("Ax", "%.2fg".format(uiState.liveAx), Modifier.weight(1f), ChartBlue)
                        MiniStat("Ay", "%.2fg".format(uiState.liveAy), Modifier.weight(1f), ChartGreen)
                        MiniStat("Az", "%.2fg".format(uiState.liveAz), Modifier.weight(1f), ChartYellow)
                        MiniStat("Speed", "%.1fm/s".format(uiState.liveSpeed), Modifier.weight(1f), Tertiary)
                    }
                }
            }
        }

        // Latest ML Anomaly Model Summary & Detected Anomalies Preview
        val latestModel = uiState.trainedModels.firstOrNull()
        if (latestModel != null) {
            Card(
                modifier = Modifier.fillMaxWidth().clickable { onNavigateToAnomalyResults() },
                colors = CardDefaults.cardColors(containerColor = SurfaceVariant),
                shape = RoundedCornerShape(14.dp)
            ) {
                Column(modifier = Modifier.padding(14.dp)) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Icon(Icons.Default.Hub, contentDescription = null, tint = Primary, modifier = Modifier.size(18.dp))
                        Spacer(Modifier.width(6.dp))
                        Text("Isolation Forest Model", style = MaterialTheme.typography.titleSmall, color = OnSurface, fontWeight = FontWeight.Bold)
                        Spacer(Modifier.weight(1f))
                        Text("Tap for Results ->", style = MaterialTheme.typography.labelSmall, color = Secondary)
                    }
                    Spacer(Modifier.height(8.dp))
                    Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                        MiniStat("Windows", "${latestModel.totalWindowsTrained}", Modifier.weight(1f), ChartBlue)
                        MiniStat("Flagged", "${latestModel.anomaliesFlagged}", Modifier.weight(1f), Tertiary)
                        MiniStat("Mean Score", "%.3f".format(latestModel.meanScore), Modifier.weight(1f), ChartGreen)
                        MiniStat("Max Score", "%.3f".format(latestModel.maxScore), Modifier.weight(1f), Error)
                    }
                    uiState.roadQualityRating?.let { rating ->
                        Spacer(Modifier.height(8.dp))
                        Text(
                            "Road Quality Rating: ${rating.scoreOutOf100}/100 (Grade ${rating.grade} • ${rating.conditionLabel})",
                            style = MaterialTheme.typography.labelMedium,
                            color = if (rating.grade in listOf("A", "B")) ChartGreen else Tertiary,
                            fontWeight = FontWeight.SemiBold
                        )
                    }
                    uiState.benchmarkRating?.let { bench ->
                        Text(
                            "Mendeley Benchmark: F1 ${"%.3f".format(bench.f1Score)} • Recall ${"%.1f%%".format(bench.recall * 100)} • Grade ${bench.modelGrade}",
                            style = MaterialTheme.typography.labelSmall,
                            color = ChartGreen
                        )
                    }
                }
            }
        }

        if (uiState.flaggedAnomalies.isNotEmpty()) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text("Detected Road Anomalies", style = MaterialTheme.typography.titleSmall, color = Tertiary, modifier = Modifier.weight(1f), fontWeight = FontWeight.Bold)
                TextButton(onClick = onNavigateToAnomalyResults) { Text("View All (${uiState.flaggedAnomalies.size})") }
            }
            uiState.flaggedAnomalies.take(3).forEach { ev ->
                Card(
                    modifier = Modifier.fillMaxWidth().clickable { onNavigateToAnomalyResults() },
                    colors = CardDefaults.cardColors(containerColor = SurfaceVariant),
                    border = BorderStroke(1.dp, Tertiary.copy(alpha = 0.45f)),
                    shape = RoundedCornerShape(10.dp)
                ) {
                    Row(modifier = Modifier.padding(12.dp), verticalAlignment = Alignment.CenterVertically) {
                        Icon(Icons.Default.WarningAmber, contentDescription = null, tint = Tertiary, modifier = Modifier.size(20.dp))
                        Spacer(Modifier.width(10.dp))
                        Column(modifier = Modifier.weight(1f)) {
                            Text(ev.heuristicType, style = MaterialTheme.typography.bodySmall, color = OnSurface, fontWeight = FontWeight.Bold)
                            Text("IF: ${"%.3f".format(ev.iforestScore)} • ${ev.severity} • ${ev.contributingFeatures}", style = MaterialTheme.typography.labelSmall, color = OnSurfaceVariant, maxLines = 1, overflow = TextOverflow.Ellipsis)
                        }
                    }
                }
            }
        }

        // Source Breakdown + Session Activity
        if (uiState.totalCount > 0) {
            val sensorCount = uiState.readings.count { it.source == "sensor" }
            val manualCount = uiState.readings.count { it.source == "manual" }
            val importCount = uiState.readings.count { it.source == "import" }
            Card(
                modifier = Modifier.fillMaxWidth(),
                colors = CardDefaults.cardColors(containerColor = SurfaceVariant),
                shape = RoundedCornerShape(14.dp)
            ) {
                Column(modifier = Modifier.padding(14.dp)) {
                    Text("Observation Breakdown", style = MaterialTheme.typography.labelMedium, color = OnSurfaceVariant)
                    Spacer(Modifier.height(8.dp))
                    SourceBar(
                        sensorFrac = sensorCount.toFloat() / uiState.totalCount,
                        manualFrac = manualCount.toFloat() / uiState.totalCount,
                        importFrac = importCount.toFloat() / uiState.totalCount
                    )
                    Spacer(Modifier.height(6.dp))
                    Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                        LegendDot(Primary, "Sensor $sensorCount")
                        LegendDot(Secondary, "Manual $manualCount")
                        LegendDot(Tertiary, "Import $importCount")
                    }
                }
            }
        }

        // Latest Recordings List
        if (uiState.sessions.isNotEmpty()) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text("Latest Recordings", style = MaterialTheme.typography.titleSmall, color = OnSurfaceVariant, modifier = Modifier.weight(1f))
                TextButton(onClick = onNavigateToData) { Text("View All") }
            }
            val sdf = SimpleDateFormat("MMM dd, HH:mm", Locale.getDefault())
            uiState.sessions.take(3).forEach { s ->
                Card(
                    modifier = Modifier.fillMaxWidth().clickable { onNavigateToData() },
                    colors = CardDefaults.cardColors(containerColor = SurfaceVariant),
                    shape = RoundedCornerShape(10.dp)
                ) {
                    Row(modifier = Modifier.padding(12.dp), verticalAlignment = Alignment.CenterVertically) {
                        Icon(
                            imageVector = when (s.source) {
                                "manual" -> Icons.Default.Edit
                                "import" -> Icons.Default.FileUpload
                                else -> Icons.Default.Sensors
                            },
                            contentDescription = null,
                            tint = when (s.source) {
                                "manual" -> Secondary
                                "import" -> Tertiary
                                else -> Primary
                            },
                            modifier = Modifier.size(20.dp)
                        )
                        Spacer(Modifier.width(10.dp))
                        Column(modifier = Modifier.weight(1f)) {
                            Text(s.sessionId, style = MaterialTheme.typography.bodySmall, color = OnSurface, fontWeight = FontWeight.SemiBold, maxLines = 1, overflow = TextOverflow.Ellipsis)
                            Text("${s.observationCount} obs • ${s.vehicleType} • ${sdf.format(Date(s.startTime))}", style = MaterialTheme.typography.labelSmall, color = OnSurfaceVariant)
                        }
                        Text(s.status, style = MaterialTheme.typography.labelSmall, color = Secondary)
                    }
                }
            }
        }

        // Quick Actions
        Text("Quick Actions", style = MaterialTheme.typography.titleSmall, color = OnSurfaceVariant)
        Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            QuickActionCard(Icons.Default.AutoGraph, "Run ML", Primary, Modifier.weight(1f), onNavigateToML)
            QuickActionCard(Icons.Default.FileUpload, "Import Data", Tertiary, Modifier.weight(1f), onNavigateToImport)
            QuickActionCard(Icons.Default.Storage, "History", Secondary, Modifier.weight(1f), onNavigateToData)
        }

        Spacer(Modifier.height(72.dp))
    }
}

@Composable
private fun ModeCard(
    badge: String,
    title: String,
    subtitle: String,
    icon: ImageVector,
    accent: Color,
    modifier: Modifier,
    onClick: () -> Unit
) {
    Card(
        modifier = modifier.clickable { onClick() },
        colors = CardDefaults.cardColors(containerColor = SurfaceVariant),
        border = BorderStroke(1.dp, accent.copy(alpha = 0.55f)),
        shape = RoundedCornerShape(16.dp)
    ) {
        Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Box(
                    modifier = Modifier.size(36.dp).clip(RoundedCornerShape(10.dp)).background(accent.copy(alpha = 0.18f)),
                    contentAlignment = Alignment.Center
                ) {
                    Icon(icon, contentDescription = null, tint = accent, modifier = Modifier.size(20.dp))
                }
                Spacer(Modifier.weight(1f))
                Text(badge, style = MaterialTheme.typography.labelSmall, color = accent, fontWeight = FontWeight.Bold)
            }
            Text(title, style = MaterialTheme.typography.titleSmall, color = OnSurface, fontWeight = FontWeight.Bold)
            Text(subtitle, style = MaterialTheme.typography.bodySmall, color = OnSurfaceVariant, maxLines = 2, overflow = TextOverflow.Ellipsis)
        }
    }
}

@Composable
private fun StatBlock(label: String, value: String, icon: ImageVector, color: Color, modifier: Modifier) {
    Card(
        modifier = modifier,
        colors = CardDefaults.cardColors(containerColor = SurfaceVariant),
        shape = RoundedCornerShape(12.dp)
    ) {
        Column(modifier = Modifier.padding(12.dp), horizontalAlignment = Alignment.CenterHorizontally) {
            Icon(icon, contentDescription = null, tint = color, modifier = Modifier.size(20.dp))
            Spacer(Modifier.height(4.dp))
            Text(value, style = MaterialTheme.typography.titleLarge, color = color, fontWeight = FontWeight.Bold)
            Text(label, style = MaterialTheme.typography.labelSmall, color = OnSurfaceVariant)
        }
    }
}

@Composable
private fun MiniStat(label: String, value: String, modifier: Modifier, color: Color) {
    Card(
        modifier = modifier,
        colors = CardDefaults.cardColors(containerColor = Surface),
        shape = RoundedCornerShape(8.dp)
    ) {
        Column(modifier = Modifier.padding(6.dp), horizontalAlignment = Alignment.CenterHorizontally) {
            Text(label, style = MaterialTheme.typography.labelSmall, color = OnSurfaceVariant)
            Text(value, style = MaterialTheme.typography.labelMedium, color = color, fontWeight = FontWeight.Bold)
        }
    }
}

@Composable
private fun QuickActionCard(icon: ImageVector, label: String, color: Color, modifier: Modifier, onClick: () -> Unit) {
    Card(
        modifier = modifier.clickable { onClick() },
        colors = CardDefaults.cardColors(containerColor = color.copy(alpha = 0.14f)),
        shape = RoundedCornerShape(12.dp),
        border = BorderStroke(1.dp, color.copy(alpha = 0.4f))
    ) {
        Column(modifier = Modifier.padding(12.dp).fillMaxWidth(), horizontalAlignment = Alignment.CenterHorizontally) {
            Icon(icon, contentDescription = null, tint = color, modifier = Modifier.size(22.dp))
            Spacer(Modifier.height(4.dp))
            Text(label, style = MaterialTheme.typography.labelMedium, color = color, fontWeight = FontWeight.Bold)
        }
    }
}

@Composable
private fun SourceBar(sensorFrac: Float, manualFrac: Float, importFrac: Float) {
    Row(modifier = Modifier.fillMaxWidth().height(10.dp).clip(RoundedCornerShape(5.dp))) {
        if (sensorFrac > 0f) Box(modifier = Modifier.weight(sensorFrac).fillMaxHeight().background(Primary))
        if (manualFrac > 0f) Box(modifier = Modifier.weight(manualFrac).fillMaxHeight().background(Secondary))
        if (importFrac > 0f) Box(modifier = Modifier.weight(importFrac).fillMaxHeight().background(Tertiary))
        val rest = 1f - sensorFrac - manualFrac - importFrac
        if (rest > 0.001f) Box(modifier = Modifier.weight(rest).fillMaxHeight().background(SurfaceVariant))
    }
}

@Composable
private fun LegendDot(color: Color, label: String) {
    Row(verticalAlignment = Alignment.CenterVertically) {
        Box(modifier = Modifier.size(8.dp).clip(CircleShape).background(color))
        Spacer(Modifier.width(4.dp))
        Text(label, style = MaterialTheme.typography.labelSmall, color = OnSurfaceVariant)
    }
}
