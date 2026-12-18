package com.avyakta.sensorml.ui.screens

import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.avyakta.sensorml.data.model.RecordingSession
import com.avyakta.sensorml.data.model.SensorReading
import com.avyakta.sensorml.ui.theme.*
import com.avyakta.sensorml.ui.viewmodel.SensorUiState
import java.text.SimpleDateFormat
import java.util.*

@Composable
fun DataScreen(
    uiState: SensorUiState,
    onDeleteReading: (SensorReading) -> Unit,
    onDeleteSession: (String) -> Unit,
    onExportCsv: (String) -> Unit,
    onExportZip: (String) -> Unit,
    onRunMlOnSession: (String) -> Unit
) {
    var selectedTab by remember { mutableStateOf(0) }
    var inspectingSession by remember { mutableStateOf<RecordingSession?>(null) }
    var sourceFilter by remember { mutableStateOf("ALL") }

    Column(modifier = Modifier.fillMaxSize().background(Background)) {
        Row(
            modifier = Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 12.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            Text("Recording History & Data", style = MaterialTheme.typography.titleLarge, color = OnBackground, fontWeight = FontWeight.Bold, modifier = Modifier.weight(1f))
            Surface(color = PrimaryContainer, shape = RoundedCornerShape(16.dp)) {
                Text("${uiState.totalCount}", modifier = Modifier.padding(horizontal = 12.dp, vertical = 4.dp), style = MaterialTheme.typography.labelLarge, color = OnPrimaryContainer, fontWeight = FontWeight.Bold)
            }
        }

        TabRow(selectedTabIndex = selectedTab, containerColor = Surface, contentColor = Primary) {
            Tab(selected = selectedTab == 0, onClick = { selectedTab = 0 }, text = { Text("Sessions (${uiState.sessions.size})") })
            Tab(selected = selectedTab == 1, onClick = { selectedTab = 1 }, text = { Text("Observations") })
        }

        when (selectedTab) {
            0 -> {
                if (uiState.sessions.isEmpty()) {
                    EmptyDataView("No Recording Sessions", "Record live smartphone sensors, add manual observations, or import a dataset.")
                } else {
                    LazyColumn(
                        modifier = Modifier.fillMaxSize(),
                        contentPadding = PaddingValues(16.dp),
                        verticalArrangement = Arrangement.spacedBy(10.dp)
                    ) {
                        items(uiState.sessions, key = { it.sessionId }) { session ->
                            SessionMetaCard(
                                session = session,
                                onClick = { inspectingSession = session },
                                onDelete = { onDeleteSession(session.sessionId) }
                            )
                        }
                        item { Spacer(Modifier.height(72.dp)) }
                    }
                }
            }
            1 -> {
                Row(modifier = Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 8.dp), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                    listOf("ALL", "sensor", "manual", "import").forEach { f ->
                        FilterChip(
                            selected = sourceFilter == f,
                            onClick = { sourceFilter = f },
                            label = { Text(f.uppercase(), style = MaterialTheme.typography.labelSmall) }
                        )
                    }
                }
                val filtered = if (sourceFilter == "ALL") uiState.readings else uiState.readings.filter { it.source == sourceFilter }
                if (filtered.isEmpty()) {
                    EmptyDataView("No Matching Observations", "Try another source filter or capture new readings.")
                } else {
                    LazyColumn(
                        modifier = Modifier.fillMaxSize(),
                        contentPadding = PaddingValues(horizontal = 16.dp, vertical = 6.dp),
                        verticalArrangement = Arrangement.spacedBy(6.dp)
                    ) {
                        items(filtered.take(400), key = { it.id }) { reading ->
                            ReadingRowCard(reading = reading, onDelete = { onDeleteReading(reading) })
                        }
                        item { Spacer(Modifier.height(72.dp)) }
                    }
                }
            }
        }
    }

    // Recording Details Modal
    inspectingSession?.let { s ->
        val sdf = SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.getDefault())
        AlertDialog(
            onDismissRequest = { inspectingSession = null },
            title = { Text("Session Details", fontWeight = FontWeight.Bold) },
            text = {
                Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                    DetailLine("ID", s.sessionId)
                    DetailLine("Source", "${s.source.uppercase()} (${s.status})")
                    DetailLine("Vehicle", s.vehicleType)
                    DetailLine("Device", s.deviceModel)
                    DetailLine("OS", s.androidVersion)
                    DetailLine("Sensors", s.availableSensors.ifBlank { "N/A" })
                    DetailLine("Observations", "${s.observationCount}")
                    DetailLine("Sampling", "Req ${s.requestedRateHz} Hz / Achieved ${"%.1f".format(s.achievedRateHz)} Hz")
                    DetailLine("GPS", if (s.hasGps) "Available" else "Unavailable")
                    DetailLine("Started", sdf.format(Date(s.startTime)))
                    if (s.endTime > 0) DetailLine("Ended", sdf.format(Date(s.endTime)))

                    Spacer(Modifier.height(8.dp))
                    Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        OutlinedButton(onClick = { onExportCsv(s.sessionId) }, modifier = Modifier.weight(1f)) {
                            Text("Export CSV", style = MaterialTheme.typography.labelSmall)
                        }
                        OutlinedButton(onClick = { onExportZip(s.sessionId) }, modifier = Modifier.weight(1f)) {
                            Text("Export ZIP", style = MaterialTheme.typography.labelSmall)
                        }
                    }
                    if (s.source != "manual") {
                        Button(
                            onClick = {
                                inspectingSession = null
                                onRunMlOnSession(s.sessionId)
                            },
                            modifier = Modifier.fillMaxWidth()
                        ) {
                            Text("Run Anomaly ML on Session")
                        }
                    }
                }
            },
            confirmButton = {
                TextButton(onClick = { inspectingSession = null }) { Text("Close") }
            },
            containerColor = SurfaceElevated
        )
    }
}

@Composable
private fun SessionMetaCard(session: RecordingSession, onClick: () -> Unit, onDelete: () -> Unit) {
    val sdf = remember { SimpleDateFormat("MMM dd, HH:mm", Locale.getDefault()) }
    var confirmDelete by remember { mutableStateOf(false) }

    Card(
        modifier = Modifier.fillMaxWidth().clickable { onClick() },
        colors = CardDefaults.cardColors(containerColor = SurfaceVariant),
        shape = RoundedCornerShape(12.dp)
    ) {
        Row(modifier = Modifier.padding(14.dp), verticalAlignment = Alignment.CenterVertically) {
            Box(
                modifier = Modifier
                    .size(44.dp)
                    .clip(RoundedCornerShape(10.dp))
                    .background(
                        when (session.source) {
                            "manual" -> SecondaryContainer
                            "import" -> TertiaryContainer
                            else -> PrimaryContainer
                        }
                    ),
                contentAlignment = Alignment.Center
            ) {
                Icon(
                    imageVector = when (session.source) {
                        "manual" -> Icons.Default.Edit
                        "import" -> Icons.Default.FileUpload
                        else -> Icons.Default.Sensors
                    },
                    contentDescription = null,
                    tint = when (session.source) {
                        "manual" -> Secondary
                        "import" -> Tertiary
                        else -> Primary
                    }
                )
            }
            Spacer(Modifier.width(12.dp))
            Column(modifier = Modifier.weight(1f)) {
                Text(session.sessionId, style = MaterialTheme.typography.titleSmall, color = OnSurface, maxLines = 1, overflow = TextOverflow.Ellipsis)
                Text(
                    "${session.observationCount} obs • ${session.vehicleType} • ${"%.1f".format(session.achievedRateHz)} Hz",
                    style = MaterialTheme.typography.bodySmall,
                    color = OnSurfaceVariant
                )
                Text("${sdf.format(Date(session.startTime))} • ${session.status}", style = MaterialTheme.typography.labelSmall, color = Secondary)
            }
            IconButton(onClick = { confirmDelete = true }) {
                Icon(Icons.Default.DeleteOutline, contentDescription = "Delete", tint = Error)
            }
        }
    }

    if (confirmDelete) {
        AlertDialog(
            onDismissRequest = { confirmDelete = false },
            title = { Text("Delete Session?") },
            text = { Text("Remove ${session.sessionId} and all ${session.observationCount} observations?") },
            confirmButton = {
                TextButton(onClick = { onDelete(); confirmDelete = false }) { Text("Delete", color = Error) }
            },
            dismissButton = {
                TextButton(onClick = { confirmDelete = false }) { Text("Cancel") }
            },
            containerColor = SurfaceElevated
        )
    }
}

@Composable
private fun ReadingRowCard(reading: SensorReading, onDelete: () -> Unit) {
    val sdf = remember { SimpleDateFormat("HH:mm:ss.SSS", Locale.getDefault()) }
    Card(
        modifier = Modifier.fillMaxWidth(),
        colors = CardDefaults.cardColors(containerColor = SurfaceVariant),
        shape = RoundedCornerShape(10.dp)
    ) {
        Row(modifier = Modifier.padding(horizontal = 12.dp, vertical = 8.dp), verticalAlignment = Alignment.CenterVertically) {
            Column(modifier = Modifier.weight(1f)) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Text(sdf.format(Date(reading.timestamp)), style = MaterialTheme.typography.labelSmall, color = OnSurfaceVariant, fontFamily = FontFamily.Monospace)
                    Spacer(Modifier.width(6.dp))
                    Text(reading.source.uppercase(), style = MaterialTheme.typography.labelSmall, color = Secondary, fontWeight = FontWeight.Bold)
                    if (reading.anomalyScore >= 0.0) {
                        Spacer(Modifier.width(6.dp))
                        Text("IF:${"%.2f".format(reading.anomalyScore)}", style = MaterialTheme.typography.labelSmall, color = if (reading.anomalyScore >= 0.6) Tertiary else ChartGreen)
                    }
                    if (reading.clusterId >= 0) {
                        Spacer(Modifier.width(6.dp))
                        Text("C${reading.clusterId}", style = MaterialTheme.typography.labelSmall, color = ClusterColors.getOrElse(reading.clusterId) { Primary })
                    }
                }
                Text(
                    "ax:${"%.3f".format(reading.ax)} ay:${"%.3f".format(reading.ay)} az:${"%.3f".format(reading.az)} | v:${"%.1f".format(reading.speed)}",
                    style = MaterialTheme.typography.bodySmall,
                    color = OnSurface,
                    fontFamily = FontFamily.Monospace
                )
                if (reading.latitude != 0.0 || reading.longitude != 0.0) {
                    Text(
                        "GPS: ${"%.5f".format(reading.latitude)}, ${"%.5f".format(reading.longitude)} | alt:${"%.1f".format(reading.altitude)}m",
                        style = MaterialTheme.typography.labelSmall,
                        color = ChartBlue,
                        fontFamily = FontFamily.Monospace
                    )
                }
                if (reading.source == "manual" && reading.observedAnomalyType.isNotBlank()) {
                    Text("Manual: ${reading.roadCondition} • ${reading.observedAnomalyType}", style = MaterialTheme.typography.labelSmall, color = Secondary)
                }
            }
            IconButton(onClick = onDelete, modifier = Modifier.size(30.dp)) {
                Icon(Icons.Default.Close, contentDescription = "Delete", tint = Error, modifier = Modifier.size(16.dp))
            }
        }
    }
}

@Composable
private fun DetailLine(label: String, value: String) {
    Row(modifier = Modifier.fillMaxWidth()) {
        Text("$label: ", style = MaterialTheme.typography.labelSmall, color = OnSurfaceVariant, fontWeight = FontWeight.Bold)
        Text(value, style = MaterialTheme.typography.bodySmall, color = OnSurface)
    }
}

@Composable
private fun EmptyDataView(title: String, msg: String) {
    Box(modifier = Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
        Column(horizontalAlignment = Alignment.CenterHorizontally, modifier = Modifier.padding(32.dp)) {
            Icon(Icons.Default.DataArray, contentDescription = null, modifier = Modifier.size(64.dp), tint = OnSurfaceVariant.copy(alpha = 0.5f))
            Spacer(Modifier.height(12.dp))
            Text(title, style = MaterialTheme.typography.titleMedium, color = OnSurface)
            Spacer(Modifier.height(4.dp))
            Text(msg, style = MaterialTheme.typography.bodySmall, color = OnSurfaceVariant)
        }
    }
}
