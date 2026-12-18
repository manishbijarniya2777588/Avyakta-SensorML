package com.avyakta.sensorml.ui.screens

import android.net.Uri
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.foundation.*
import androidx.compose.foundation.layout.*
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
import androidx.compose.ui.unit.dp
import com.avyakta.sensorml.ui.theme.*
import com.avyakta.sensorml.ui.viewmodel.ImportStatus
import com.avyakta.sensorml.ui.viewmodel.SensorUiState

@Composable
fun ImportScreen(
    uiState: SensorUiState,
    onInspectUri: (Uri) -> Unit,
    onConfirmImport: (Map<String, String>) -> Unit,
    onStartRealtimeStream: (Map<String, String>) -> Unit,
    onStartRealtimeSampleStream: () -> Unit,
    onStopRealtimeStream: () -> Unit,
    onSetStreamSpeed: (Int) -> Unit,
    onCancelSchema: () -> Unit,
    onLoadSampleDataset: () -> Unit,
    onBenchmarkMendeley: () -> Unit,
    onClearAll: () -> Unit,
    onClearImportStatus: () -> Unit
) {
    var showClearDialog by remember { mutableStateOf(false) }

    val filePicker = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.OpenDocument()
    ) { uri: Uri? ->
        uri?.let { onInspectUri(it) }
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(Background)
            .verticalScroll(rememberScrollState())
            .padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(14.dp)
    ) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Icon(Icons.Default.FileUpload, contentDescription = null, tint = Tertiary, modifier = Modifier.size(28.dp))
            Spacer(Modifier.width(8.dp))
            Text("Dataset Upload & Live Stream", style = MaterialTheme.typography.headlineSmall, color = OnBackground, fontWeight = FontWeight.Bold)
        }

        // Live Real-Time Dataset Streaming Card (when active)
        AnimatedVisibility(visible = uiState.isStreamingDataset) {
            val isAnom = uiState.liveAnomalyScore >= uiState.anomalyThreshold
            val mlColor = if (isAnom) Error else ChartGreen
            Card(
                modifier = Modifier.fillMaxWidth(),
                colors = CardDefaults.cardColors(containerColor = SurfaceVariant),
                border = BorderStroke(1.dp, Secondary.copy(alpha = 0.7f)),
                shape = RoundedCornerShape(16.dp)
            ) {
                Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Icon(Icons.Default.Stream, contentDescription = null, tint = Secondary)
                        Spacer(Modifier.width(6.dp))
                        Text("REAL-TIME DATASET UPLOAD", style = MaterialTheme.typography.labelLarge, color = Secondary, fontWeight = FontWeight.Bold, modifier = Modifier.weight(1f))
                        Text("${uiState.streamUploadedRows}/${uiState.streamTotalRows}", style = MaterialTheme.typography.labelMedium, color = OnSurface)
                    }
                    LinearProgressIndicator(
                        progress = { uiState.streamProgress },
                        modifier = Modifier.fillMaxWidth().height(8.dp).clip(RoundedCornerShape(4.dp)),
                        color = Secondary,
                        trackColor = Surface
                    )
                    Text(
                        "Live ML Surface: ${uiState.liveSurfaceStatus}",
                        style = MaterialTheme.typography.bodySmall,
                        color = mlColor,
                        fontWeight = FontWeight.SemiBold
                    )
                    Text(
                        "IF Score: ${"%.3f".format(uiState.liveAnomalyScore)} | Flagged: ${uiState.liveAnomaliesDetected} | Ax:${"%.2f".format(uiState.liveAx)} Ay:${"%.2f".format(uiState.liveAy)} Az:${"%.2f".format(uiState.liveAz)}",
                        style = MaterialTheme.typography.labelSmall,
                        color = OnSurfaceVariant,
                        fontFamily = FontFamily.Monospace
                    )
                    Button(
                        onClick = onStopRealtimeStream,
                        modifier = Modifier.fillMaxWidth(),
                        colors = ButtonDefaults.buttonColors(containerColor = Error)
                    ) {
                        Icon(Icons.Default.Stop, contentDescription = null)
                        Spacer(Modifier.width(6.dp))
                        Text("Stop Live Stream")
                    }
                }
            }
        }

        // Dynamic Import Card (CSV / TXT / JSON / ZIP)
        Card(
            modifier = Modifier.fillMaxWidth(),
            colors = CardDefaults.cardColors(containerColor = SurfaceVariant),
            shape = RoundedCornerShape(16.dp)
        ) {
            Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                Text("Upload Dataset (Batch or Real-Time Stream)", style = MaterialTheme.typography.titleMedium, color = OnSurface, fontWeight = FontWeight.Bold)
                Text(
                    "Supports CSV, TXT (comma/tab/space), JSON/JSONL, and ZIP archives (including nested folders) with automatic schema discovery, manual column mapping, and live real-time streaming inference.",
                    style = MaterialTheme.typography.bodySmall,
                    color = OnSurfaceVariant
                )

                // Stream speed selector
                Text("Real-Time Stream Speed", style = MaterialTheme.typography.labelSmall, color = OnSurfaceVariant)
                Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                    listOf(1, 5, 10, 25).forEach { mult ->
                        FilterChip(
                            selected = uiState.streamSpeedMultiplier == mult,
                            onClick = { onSetStreamSpeed(mult) },
                            label = { Text("${mult}x") },
                            modifier = Modifier.weight(1f)
                        )
                    }
                }

                Button(
                    onClick = { filePicker.launch(arrayOf("*/*")) },
                    modifier = Modifier.fillMaxWidth().height(48.dp),
                    shape = RoundedCornerShape(10.dp),
                    colors = ButtonDefaults.buttonColors(containerColor = Tertiary)
                ) {
                    Icon(Icons.Default.FolderOpen, contentDescription = null, tint = OnBackground)
                    Spacer(Modifier.width(8.dp))
                    Text("Upload File (CSV / TXT / JSON / ZIP)", color = OnBackground, fontWeight = FontWeight.Bold)
                }

                Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    OutlinedButton(
                        onClick = onLoadSampleDataset,
                        modifier = Modifier.weight(1f),
                        shape = RoundedCornerShape(10.dp),
                        border = BorderStroke(1.dp, Secondary)
                    ) {
                        Text("Batch Sample + ML", color = Secondary, style = MaterialTheme.typography.labelSmall, fontWeight = FontWeight.Bold)
                    }
                    OutlinedButton(
                        onClick = onStartRealtimeSampleStream,
                        modifier = Modifier.weight(1f),
                        enabled = !uiState.isStreamingDataset,
                        shape = RoundedCornerShape(10.dp),
                        border = BorderStroke(1.dp, Primary)
                    ) {
                        Text("Stream Sample Live", color = Primary, style = MaterialTheme.typography.labelSmall, fontWeight = FontWeight.Bold)
                    }
                }

                OutlinedButton(
                    onClick = onBenchmarkMendeley,
                    modifier = Modifier.fillMaxWidth().height(44.dp),
                    enabled = !uiState.isStreamingDataset && !uiState.isRunningML,
                    shape = RoundedCornerShape(10.dp),
                    border = BorderStroke(1.dp, ChartGreen)
                ) {
                    Icon(Icons.Default.Verified, contentDescription = null, tint = ChartGreen, modifier = Modifier.size(18.dp))
                    Spacer(Modifier.width(8.dp))
                    Text("Import & Rate Mendeley Indian Bus Benchmark", color = ChartGreen, style = MaterialTheme.typography.labelMedium, fontWeight = FontWeight.Bold)
                }
            }
        }

        // Import Status Banner
        when (val status = uiState.importStatus) {
            is ImportStatus.Loading -> {
                Card(colors = CardDefaults.cardColors(containerColor = SurfaceVariant), shape = RoundedCornerShape(12.dp)) {
                    Row(modifier = Modifier.padding(16.dp), verticalAlignment = Alignment.CenterVertically) {
                        CircularProgressIndicator(modifier = Modifier.size(22.dp), color = Tertiary, strokeWidth = 2.dp)
                        Spacer(Modifier.width(12.dp))
                        Text("Processing dataset...", style = MaterialTheme.typography.bodyMedium, color = OnSurface)
                    }
                }
            }
            is ImportStatus.Success -> {
                Card(colors = CardDefaults.cardColors(containerColor = PrimaryContainer), shape = RoundedCornerShape(12.dp)) {
                    Row(modifier = Modifier.padding(14.dp), verticalAlignment = Alignment.CenterVertically) {
                        Icon(Icons.Default.CheckCircle, contentDescription = null, tint = ChartGreen)
                        Spacer(Modifier.width(10.dp))
                        Column(modifier = Modifier.weight(1f)) {
                            Text("Uploaded ${status.count} observations", style = MaterialTheme.typography.titleSmall, color = OnPrimaryContainer, fontWeight = FontWeight.Bold)
                            Text("Session: ${status.sessionId} (skipped rows: ${status.errors})", style = MaterialTheme.typography.bodySmall, color = OnPrimaryContainer)
                        }
                        IconButton(onClick = onClearImportStatus) {
                            Icon(Icons.Default.Close, contentDescription = null, tint = OnPrimaryContainer)
                        }
                    }
                }
            }
            is ImportStatus.Error -> {
                Card(colors = CardDefaults.cardColors(containerColor = ErrorContainer), shape = RoundedCornerShape(12.dp)) {
                    Row(modifier = Modifier.padding(14.dp), verticalAlignment = Alignment.CenterVertically) {
                        Icon(Icons.Default.Error, contentDescription = null, tint = Error)
                        Spacer(Modifier.width(10.dp))
                        Text(status.message, style = MaterialTheme.typography.bodySmall, color = OnError, modifier = Modifier.weight(1f))
                        IconButton(onClick = onClearImportStatus) {
                            Icon(Icons.Default.Close, contentDescription = null, tint = OnError)
                        }
                    }
                }
            }
            else -> {}
        }

        // Schema Discovery & Manual Column Mapping + Explorer Card
        uiState.discoveredSchema?.let { schema ->
            var mapping by remember(schema.preservedFilePath) { mutableStateOf(schema.autoMapping) }

            Card(
                colors = CardDefaults.cardColors(containerColor = SurfaceVariant),
                border = BorderStroke(1.dp, Secondary.copy(alpha = 0.6f)),
                shape = RoundedCornerShape(14.dp)
            ) {
                Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Text("Discovered Schema: ${schema.fileName} (${schema.format})", style = MaterialTheme.typography.titleSmall, color = Secondary, fontWeight = FontWeight.Bold)
                    Text("Detected ${schema.columns.size} columns. Auto-mapped ${mapping.size} sensor fields:", style = MaterialTheme.typography.bodySmall, color = OnSurfaceVariant)

                    val importantFields = listOf("time", "ax", "ay", "az", "gx", "gy", "gz", "lat", "lon", "speed", "altitude")
                    importantFields.forEach { stdField ->
                        var expanded by remember { mutableStateOf(false) }
                        val currentCol = mapping[stdField] ?: "(unmapped)"
                        Row(modifier = Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                            Text(stdField, style = MaterialTheme.typography.labelMedium, color = OnSurface, modifier = Modifier.width(80.dp), fontFamily = FontFamily.Monospace)
                            Box {
                                OutlinedButton(onClick = { expanded = true }) {
                                    Text(currentCol, style = MaterialTheme.typography.labelSmall)
                                }
                                DropdownMenu(expanded = expanded, onDismissRequest = { expanded = false }) {
                                    DropdownMenuItem(
                                        text = { Text("(unmapped)") },
                                        onClick = {
                                            mapping = mapping.toMutableMap().apply { remove(stdField) }
                                            expanded = false
                                        }
                                    )
                                    schema.columns.forEach { col ->
                                        DropdownMenuItem(
                                            text = { Text(col) },
                                            onClick = {
                                                mapping = mapping.toMutableMap().apply { put(stdField, col) }
                                                expanded = false
                                            }
                                        )
                                    }
                                }
                            }
                        }
                    }

                    if (schema.previewRows.isNotEmpty()) {
                        Text("Dataset Explorer Preview:", style = MaterialTheme.typography.labelMedium, color = OnSurfaceVariant)
                        Box(
                            modifier = Modifier
                                .fillMaxWidth()
                                .clip(RoundedCornerShape(8.dp))
                                .background(Surface)
                                .padding(8.dp)
                                .horizontalScroll(rememberScrollState())
                        ) {
                            Column {
                                Text(schema.columns.joinToString(" | "), style = MaterialTheme.typography.labelSmall, color = Secondary, fontFamily = FontFamily.Monospace)
                                schema.previewRows.take(3).forEach { row ->
                                    Text(row.joinToString(" | "), style = MaterialTheme.typography.labelSmall, color = OnSurfaceVariant, fontFamily = FontFamily.Monospace)
                                }
                            }
                        }
                    }

                    Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        OutlinedButton(onClick = onCancelSchema, modifier = Modifier.weight(0.7f)) {
                            Text("Cancel", style = MaterialTheme.typography.labelSmall)
                        }
                        Button(onClick = { onConfirmImport(mapping) }, modifier = Modifier.weight(1f)) {
                            Text("Import + Detect", style = MaterialTheme.typography.labelSmall)
                        }
                        Button(
                            onClick = { onStartRealtimeStream(mapping) },
                            modifier = Modifier.weight(1f),
                            colors = ButtonDefaults.buttonColors(containerColor = Secondary, contentColor = OnSecondary)
                        ) {
                            Text("Stream Live", style = MaterialTheme.typography.labelSmall, fontWeight = FontWeight.Bold)
                        }
                    }
                }
            }
        }

        // About Avyakta & ML Methodology
        Card(
            colors = CardDefaults.cardColors(containerColor = SurfaceVariant),
            shape = RoundedCornerShape(12.dp)
        ) {
            Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                Text("About Avyakta", style = MaterialTheme.typography.titleSmall, color = OnSurface, fontWeight = FontWeight.Bold)
                Text(
                    "Avyakta v1.0 • Offline-first Road Anomaly Detection Platform.\n• Live hardware telemetry + real-time dataset stream upload.\n• Unsupervised ML: Isolation Forest (10-feature sliding windows) + Local Outlier Factor + K-Means++.\n• Preserves original uploaded files locally without internet access.",
                    style = MaterialTheme.typography.bodySmall,
                    color = OnSurfaceVariant
                )
            }
        }

        // Danger Zone
        Card(
            modifier = Modifier.fillMaxWidth(),
            colors = CardDefaults.cardColors(containerColor = ErrorContainer),
            shape = RoundedCornerShape(12.dp),
            border = BorderStroke(1.dp, Error.copy(alpha = 0.5f))
        ) {
            Column(modifier = Modifier.padding(14.dp)) {
                Text("Database Management", style = MaterialTheme.typography.titleSmall, color = Error, fontWeight = FontWeight.Bold)
                Spacer(Modifier.height(8.dp))
                OutlinedButton(
                    onClick = { showClearDialog = true },
                    modifier = Modifier.fillMaxWidth(),
                    colors = ButtonDefaults.outlinedButtonColors(contentColor = Error),
                    border = BorderStroke(1.dp, Error)
                ) {
                    Icon(Icons.Default.DeleteForever, contentDescription = null)
                    Spacer(Modifier.width(8.dp))
                    Text("Clear All Readings, Sessions & Models")
                }
            }
        }

        Spacer(Modifier.height(72.dp))
    }

    if (showClearDialog) {
        AlertDialog(
            onDismissRequest = { showClearDialog = false },
            title = { Text("Clear All Data?") },
            text = { Text("Permanently remove all ${uiState.totalCount} readings, sessions, anomaly events, and trained models?") },
            confirmButton = {
                Button(
                    onClick = { onClearAll(); showClearDialog = false },
                    colors = ButtonDefaults.buttonColors(containerColor = Error)
                ) { Text("Delete Everything") }
            },
            dismissButton = {
                TextButton(onClick = { showClearDialog = false }) { Text("Cancel") }
            },
            containerColor = SurfaceElevated
        )
    }
}
