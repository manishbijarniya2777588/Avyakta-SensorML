package com.avyakta.sensorml.ui.screens

import androidx.compose.animation.AnimatedVisibility
import androidx.compose.foundation.*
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
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import com.avyakta.sensorml.data.model.AnomalyEvent
import com.avyakta.sensorml.data.model.ClusterResult
import com.avyakta.sensorml.ui.theme.*
import com.avyakta.sensorml.ui.viewmodel.SensorUiState
import org.json.JSONArray
import java.text.SimpleDateFormat
import java.util.*

@Composable
fun MLScreen(
    uiState: SensorUiState,
    onSelectMlTab: (Int) -> Unit,
    onTrainAndDetectAnomalies: (String?) -> Unit,
    onScoreWithSavedModel: (String?) -> Unit,
    onSetNTrees: (Int) -> Unit,
    onSetWindowSize: (Int) -> Unit,
    onSetThreshold: (Double) -> Unit,
    onExportAnomaliesCsv: () -> Unit,
    onRunClustering: (String?) -> Unit,
    onFindOptimalK: (String?) -> Unit,
    onSetK: (Int) -> Unit
) {
    val selectedTab = uiState.selectedMlTab
    var selectedSession by remember { mutableStateOf<String?>(null) }
    var showSessionPicker by remember { mutableStateOf(false) }

    val tabs = listOf("Anomaly ML", "Results (${uiState.flaggedAnomalies.size})", "K-Means")

    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(Background)
    ) {
        // Header + Data Scope Picker
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 16.dp, vertical = 12.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            Icon(Icons.Default.AutoGraph, contentDescription = null, tint = Primary, modifier = Modifier.size(26.dp))
            Spacer(Modifier.width(8.dp))
            Column(modifier = Modifier.weight(1f)) {
                Text("On-Device ML Engine", style = MaterialTheme.typography.titleLarge, color = OnBackground, fontWeight = FontWeight.Bold)
                Text(
                    selectedSession?.take(24) ?: "Scope: All Sensor & Imported Streams",
                    style = MaterialTheme.typography.labelSmall,
                    color = OnSurfaceVariant
                )
            }
            OutlinedButton(onClick = { showSessionPicker = true }) {
                Text(if (selectedSession == null) "All Data" else "Filtered", style = MaterialTheme.typography.labelSmall)
            }
        }

        TabRow(selectedTabIndex = selectedTab, containerColor = Surface, contentColor = Primary) {
            tabs.forEachIndexed { idx, title ->
                Tab(
                    selected = selectedTab == idx,
                    onClick = { onSelectMlTab(idx) },
                    text = { Text(title, maxLines = 1, style = MaterialTheme.typography.labelMedium) }
                )
            }
        }

        when (selectedTab) {
            0 -> AnomalyTrainingTab(
                uiState = uiState,
                selectedSession = selectedSession,
                onTrainAndDetect = onTrainAndDetectAnomalies,
                onScoreExisting = onScoreWithSavedModel,
                onSetNTrees = onSetNTrees,
                onSetWindowSize = onSetWindowSize,
                onSetThreshold = onSetThreshold,
                onViewResults = { onSelectMlTab(1) }
            )
            1 -> AnomalyResultsTab(
                uiState = uiState,
                onExportCsv = onExportAnomaliesCsv
            )
            2 -> KMeansClusteringTab(
                uiState = uiState,
                selectedSession = selectedSession,
                onRunClustering = onRunClustering,
                onFindOptimalK = onFindOptimalK,
                onSetK = onSetK
            )
        }
    }

    if (showSessionPicker) {
        AlertDialog(
            onDismissRequest = { showSessionPicker = false },
            title = { Text("Select Dataset / Session") },
            text = {
                LazyColumn(modifier = Modifier.heightIn(max = 300.dp)) {
                    item {
                        ListItem(
                            headlineContent = { Text("All Continuous Streams") },
                            leadingContent = { Icon(Icons.Default.SelectAll, contentDescription = null) },
                            modifier = Modifier.clickable {
                                selectedSession = null
                                showSessionPicker = false
                            }
                        )
                        HorizontalDivider()
                    }
                    items(uiState.sessionIds) { sid ->
                        ListItem(
                            headlineContent = { Text(sid.take(30), style = MaterialTheme.typography.bodySmall) },
                            modifier = Modifier.clickable {
                                selectedSession = sid
                                showSessionPicker = false
                            }
                        )
                    }
                }
            },
            confirmButton = { TextButton(onClick = { showSessionPicker = false }) { Text("Close") } },
            containerColor = SurfaceElevated
        )
    }
}

@Composable
private fun AnomalyTrainingTab(
    uiState: SensorUiState,
    selectedSession: String?,
    onTrainAndDetect: (String?) -> Unit,
    onScoreExisting: (String?) -> Unit,
    onSetNTrees: (Int) -> Unit,
    onSetWindowSize: (Int) -> Unit,
    onSetThreshold: (Double) -> Unit,
    onViewResults: () -> Unit
) {
    val streamCount = remember(uiState.readings, selectedSession) {
        val base = if (selectedSession != null) uiState.readings.filter { it.sessionId == selectedSession } else uiState.readings
        base.count { it.source != "manual" }
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(14.dp)
    ) {
        // Scientific Honesty & Methodology Card
        Card(
            colors = CardDefaults.cardColors(containerColor = PrimaryContainer.copy(alpha = 0.55f)),
            shape = RoundedCornerShape(12.dp)
        ) {
            Column(modifier = Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                Text("Unsupervised Road Anomaly Pipeline", style = MaterialTheme.typography.titleSmall, color = OnPrimaryContainer, fontWeight = FontWeight.Bold)
                Text(
                    "Pipeline: Gravity-compensated signal -> Sliding time-window segmentation -> 10 statistical features (RMS, StdDev, Variance, Peak, Peak-to-Peak, Energy, Skewness, Kurtosis, Gyro RMS, Speed) -> Isolation Forest (primary) + Local Outlier Factor (comparison).",
                    style = MaterialTheme.typography.bodySmall,
                    color = OnPrimaryContainer
                )
                Text(
                    "Available continuous stream observations: $streamCount (manual entries excluded from time-window training).",
                    style = MaterialTheme.typography.labelSmall,
                    color = Secondary,
                    fontWeight = FontWeight.Bold
                )
            }
        }

        // Hyperparameters
        Card(
            colors = CardDefaults.cardColors(containerColor = SurfaceVariant),
            shape = RoundedCornerShape(14.dp)
        ) {
            Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                Text("Model Configuration", style = MaterialTheme.typography.titleSmall, color = OnSurface, fontWeight = FontWeight.Bold)

                // Trees
                Text("Isolation Trees: ${uiState.nTrees}", style = MaterialTheme.typography.labelMedium, color = OnSurfaceVariant)
                Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                    listOf(50, 100, 150, 200).forEach { n ->
                        FilterChip(
                            selected = uiState.nTrees == n,
                            onClick = { onSetNTrees(n) },
                            label = { Text("$n") },
                            modifier = Modifier.weight(1f)
                        )
                    }
                }

                // Window size
                Text("Window Size (samples, 50% overlap): ${uiState.windowSizeSamples}", style = MaterialTheme.typography.labelMedium, color = OnSurfaceVariant)
                Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                    listOf(10, 20, 30, 50).forEach { w ->
                        FilterChip(
                            selected = uiState.windowSizeSamples == w,
                            onClick = { onSetWindowSize(w) },
                            label = { Text("$w") },
                            modifier = Modifier.weight(1f)
                        )
                    }
                }

                // Anomaly score threshold
                Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                    Text("Anomaly Score Threshold", style = MaterialTheme.typography.labelMedium, color = OnSurfaceVariant)
                    Text("%.2f".format(uiState.anomalyThreshold), style = MaterialTheme.typography.labelLarge, color = Tertiary, fontWeight = FontWeight.Bold)
                }
                Slider(
                    value = uiState.anomalyThreshold.toFloat(),
                    onValueChange = { onSetThreshold(it.toDouble()) },
                    valueRange = 0.50f..0.80f
                )
            }
        }

        // Train & Score Controls
        Button(
            onClick = { onTrainAndDetect(selectedSession) },
            modifier = Modifier.fillMaxWidth().height(50.dp),
            enabled = !uiState.isRunningML && streamCount >= 16,
            shape = RoundedCornerShape(12.dp),
            colors = ButtonDefaults.buttonColors(containerColor = Primary)
        ) {
            Icon(Icons.Default.Psychology, contentDescription = null)
            Spacer(Modifier.width(8.dp))
            Text("Train Isolation Forest & Detect", fontWeight = FontWeight.Bold)
        }

        if (uiState.trainedModels.isNotEmpty()) {
            OutlinedButton(
                onClick = { onScoreExisting(selectedSession) },
                modifier = Modifier.fillMaxWidth().height(46.dp),
                enabled = !uiState.isRunningML && streamCount >= 4,
                shape = RoundedCornerShape(12.dp),
                border = BorderStroke(1.dp, Secondary)
            ) {
                Icon(Icons.Default.ModelTraining, contentDescription = null, tint = Secondary)
                Spacer(Modifier.width(8.dp))
                Text("Score Using Saved Model", color = Secondary, fontWeight = FontWeight.Bold)
            }
        }

        AnimatedVisibility(visible = uiState.isRunningML) {
            Column {
                LinearProgressIndicator(progress = { uiState.mlProgress }, modifier = Modifier.fillMaxWidth(), color = Primary)
                Spacer(Modifier.height(4.dp))
                Text(uiState.mlStatus, style = MaterialTheme.typography.bodySmall, color = OnSurfaceVariant)
            }
        }

        if (uiState.mlStatus.isNotEmpty() && !uiState.isRunningML) {
            Card(
                colors = CardDefaults.cardColors(containerColor = SurfaceVariant),
                shape = RoundedCornerShape(10.dp)
            ) {
                Row(modifier = Modifier.padding(12.dp), verticalAlignment = Alignment.CenterVertically) {
                    Icon(Icons.Default.Analytics, contentDescription = null, tint = Secondary)
                    Spacer(Modifier.width(8.dp))
                    Text(uiState.mlStatus, style = MaterialTheme.typography.bodySmall, color = OnSurface, modifier = Modifier.weight(1f))
                }
            }
        }

        // Latest Trained Model Honest Unsupervised Metrics
        uiState.trainedModels.firstOrNull()?.let { model ->
            Card(
                colors = CardDefaults.cardColors(containerColor = SurfaceVariant),
                shape = RoundedCornerShape(14.dp)
            ) {
                Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Text("Latest Trained Model", style = MaterialTheme.typography.titleSmall, color = OnSurface, fontWeight = FontWeight.Bold, modifier = Modifier.weight(1f))
                        TextButton(onClick = onViewResults) { Text("Inspect Anomalies ->") }
                    }
                    Text("Model ID: ${model.modelId} • Scope: ${model.trainingSessionScope}", style = MaterialTheme.typography.labelSmall, color = OnSurfaceVariant)
                    Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                        MetricChip("Windows", "${model.totalWindowsTrained}", Modifier.weight(1f), ChartBlue)
                        MetricChip("Flagged", "${model.anomaliesFlagged}", Modifier.weight(1f), Tertiary)
                        MetricChip("Mean IF", "%.3f".format(model.meanScore), Modifier.weight(1f), ChartGreen)
                        MetricChip("Max IF", "%.3f".format(model.maxScore), Modifier.weight(1f), Error)
                    }
                    Text(
                        "Note: Unsupervised Isolation Forest & LOF report anomaly scores rather than classification accuracy because no verified ground-truth labels exist.",
                        style = MaterialTheme.typography.labelSmall,
                        color = OnSurfaceVariant
                    )
                }
            }
        }

        Spacer(Modifier.height(72.dp))
    }
}

@Composable
private fun AnomalyResultsTab(
    uiState: SensorUiState,
    onExportCsv: () -> Unit
) {
    var showAllWindows by remember { mutableStateOf(false) }
    var typeFilter by remember { mutableStateOf("ALL") }

    val baseList = if (showAllWindows) uiState.anomalyEvents else uiState.flaggedAnomalies
    val listToShow = remember(baseList, typeFilter) {
        when (typeFilter) {
            "POTHOLE" -> baseList.filter { it.heuristicType.contains("Pothole", ignoreCase = true) }
            "BUMP" -> baseList.filter { it.heuristicType.contains("Bump", ignoreCase = true) }
            "ROUGH" -> baseList.filter { it.heuristicType.contains("Rough", ignoreCase = true) }
            "VIBRATION" -> baseList.filter { it.heuristicType.contains("Vibration", ignoreCase = true) }
            else -> baseList
        }
    }

    val flagged = uiState.flaggedAnomalies
    val potholeCount = flagged.count { it.heuristicType.contains("Pothole", true) }
    val bumpCount = flagged.count { it.heuristicType.contains("Bump", true) }
    val roughCount = flagged.count { it.heuristicType.contains("Rough", true) }
    val vibCount = flagged.count { it.heuristicType.contains("Vibration", true) }
    val consensusCount = flagged.count { it.lofScore >= 1.5 }

    Column(modifier = Modifier.fillMaxSize()) {
        Row(
            modifier = Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 8.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            FilterChip(
                selected = !showAllWindows,
                onClick = { showAllWindows = false },
                label = { Text("Flagged (${uiState.flaggedAnomalies.size})") }
            )
            Spacer(Modifier.width(8.dp))
            FilterChip(
                selected = showAllWindows,
                onClick = { showAllWindows = true },
                label = { Text("All Windows (${uiState.anomalyEvents.size})") }
            )
            Spacer(Modifier.weight(1f))
            if (uiState.anomalyEvents.isNotEmpty()) {
                OutlinedButton(onClick = onExportCsv) {
                    Icon(Icons.Default.Download, contentDescription = null, modifier = Modifier.size(16.dp))
                    Spacer(Modifier.width(4.dp))
                    Text("CSV", style = MaterialTheme.typography.labelSmall)
                }
            }
        }

        if (flagged.isNotEmpty()) {
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .horizontalScroll(rememberScrollState())
                    .padding(horizontal = 16.dp),
                horizontalArrangement = Arrangement.spacedBy(6.dp)
            ) {
                listOf(
                    "ALL" to "All (${baseList.size})",
                    "POTHOLE" to "Potholes ($potholeCount)",
                    "BUMP" to "Bumps ($bumpCount)",
                    "ROUGH" to "Rough ($roughCount)",
                    "VIBRATION" to "Vibration ($vibCount)"
                ).forEach { (key, label) ->
                    FilterChip(
                        selected = typeFilter == key,
                        onClick = { typeFilter = key },
                        label = { Text(label, style = MaterialTheme.typography.labelSmall) }
                    )
                }
            }
        }

        if (listToShow.isEmpty()) {
            Box(modifier = Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
                Column(horizontalAlignment = Alignment.CenterHorizontally, modifier = Modifier.padding(32.dp)) {
                    Icon(Icons.Default.SearchOff, contentDescription = null, modifier = Modifier.size(56.dp), tint = OnSurfaceVariant)
                    Spacer(Modifier.height(10.dp))
                    Text("No Anomaly Results Yet", style = MaterialTheme.typography.titleMedium, color = OnSurface)
                    Text(
                        "Record sensor data on the Record tab (auto-analyzes on STOP) or upload a dataset on Import, or train in Anomaly ML.",
                        style = MaterialTheme.typography.bodySmall,
                        color = OnSurfaceVariant
                    )
                }
            }
        } else {
            LazyColumn(
                modifier = Modifier.fillMaxSize(),
                contentPadding = PaddingValues(16.dp),
                verticalArrangement = Arrangement.spacedBy(10.dp)
            ) {
                if (flagged.isNotEmpty()) {
                    item {
                        Card(
                            colors = CardDefaults.cardColors(containerColor = PrimaryContainer.copy(alpha = 0.45f)),
                            shape = RoundedCornerShape(14.dp)
                        ) {
                            Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                                Text("Possible Road Anomalies Summary", style = MaterialTheme.typography.titleSmall, color = OnPrimaryContainer, fontWeight = FontWeight.Bold)
                                Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                                    MetricChip("Potholes", "$potholeCount", Modifier.weight(1f), Error)
                                    MetricChip("Bumps", "$bumpCount", Modifier.weight(1f), Tertiary)
                                    MetricChip("Rough", "$roughCount", Modifier.weight(1f), ChartYellow)
                                    MetricChip("IF+LOF", "$consensusCount", Modifier.weight(1f), Secondary)
                                }
                                Text(
                                    "Peak impact: ${"%.2fg".format(flagged.maxOf { it.peakAccel })} • Highest IF Score: ${"%.3f".format(flagged.maxOf { it.iforestScore })}. Surface types are heuristic interpretations unless verified with ground-truth road labels.",
                                    style = MaterialTheme.typography.labelSmall,
                                    color = OnPrimaryContainer
                                )
                            }
                        }
                    }
                }

                items(listToShow.take(300), key = { it.id }) { event ->
                    AnomalyEventCard(event)
                }

                if (uiState.manualReadings.isNotEmpty()) {
                    item {
                        Card(
                            colors = CardDefaults.cardColors(containerColor = SecondaryContainer.copy(alpha = 0.45f)),
                            shape = RoundedCornerShape(12.dp)
                        ) {
                            Column(modifier = Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                                Text("User-Entered Manual Reports (${uiState.manualReadings.size}) — Ground Reference Only", style = MaterialTheme.typography.labelLarge, color = Secondary, fontWeight = FontWeight.Bold)
                                uiState.manualReadings.take(3).forEach { m ->
                                    Text(
                                        "• ${m.vehicleType}: ${m.roadCondition} / ${m.observedAnomalyType} (v=${"%.1f".format(m.speed)}) ${if (m.notes.isNotBlank()) "- ${m.notes}" else ""}",
                                        style = MaterialTheme.typography.bodySmall,
                                        color = OnSecondaryContainer
                                    )
                                }
                            }
                        }
                    }
                }

                item { Spacer(Modifier.height(72.dp)) }
            }
        }
    }
}

@Composable
private fun AnomalyEventCard(event: AnomalyEvent) {
    val sdf = remember { SimpleDateFormat("MMM dd HH:mm:ss", Locale.getDefault()) }
    val sevColor = when (event.severity) {
        "CRITICAL" -> Error
        "HIGH" -> Tertiary
        "MEDIUM" -> ChartYellow
        else -> ChartGreen
    }
    val lofAgrees = event.isAnomaly && event.lofScore >= 1.5
    val windowSec = ((event.windowEndMs - event.windowStartMs).coerceAtLeast(100L)) / 1000.0
    val diagnosticText = remember(event.id) {
        when {
            event.heuristicType.contains("Pothole", true) ->
                "Sharp asymmetric jolt (peak ${"%.2fg".format(event.peakAccel)}, kurtosis ${"%.1f".format(event.kurtosis)}, skew ${"%.2f".format(event.skewness)}) consistent with a localized pothole or pavement depression."
            event.heuristicType.contains("Bump", true) ->
                "Upward impulsive crest (peak ${"%.2fg".format(event.peakAccel)}, P2P ${"%.2fg".format(event.peakToPeak)}) typical of a speed breaker, joint, or raised obstacle."
            event.heuristicType.contains("Rough", true) ->
                "Sustained multi-sample vibration energy (RMS ${"%.3fg".format(event.rms)}, variance ${"%.4f".format(event.variance)}) indicating rough or deteriorated surface."
            event.isAnomaly ->
                "Statistically isolated motion signature (${event.contributingFeatures}) deviating from baseline driving dynamics."
            else ->
                "Baseline road surface within normal Isolation Forest path depth."
        }
    }

    Card(
        modifier = Modifier.fillMaxWidth(),
        colors = CardDefaults.cardColors(containerColor = SurfaceVariant),
        border = if (event.isAnomaly) BorderStroke(1.dp, sevColor.copy(alpha = 0.55f)) else null,
        shape = RoundedCornerShape(12.dp)
    ) {
        Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Surface(color = sevColor.copy(alpha = 0.18f), shape = RoundedCornerShape(6.dp)) {
                    Text(
                        event.severity,
                        modifier = Modifier.padding(horizontal = 8.dp, vertical = 3.dp),
                        style = MaterialTheme.typography.labelSmall,
                        color = sevColor,
                        fontWeight = FontWeight.Bold
                    )
                }
                Spacer(Modifier.width(8.dp))
                Text(
                    event.heuristicType,
                    style = MaterialTheme.typography.titleSmall,
                    color = OnSurface,
                    fontWeight = FontWeight.Bold,
                    modifier = Modifier.weight(1f)
                )
                if (lofAgrees) {
                    Surface(color = SecondaryContainer, shape = RoundedCornerShape(6.dp)) {
                        Text("IF+LOF", modifier = Modifier.padding(horizontal = 6.dp, vertical = 2.dp), style = MaterialTheme.typography.labelSmall, color = Secondary, fontWeight = FontWeight.Bold)
                    }
                }
            }

            Text(diagnosticText, style = MaterialTheme.typography.bodySmall, color = OnSurface)

            Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                MetricChip("IForest Score", "%.3f".format(event.iforestScore), Modifier.weight(1f), sevColor)
                MetricChip("LOF Score", if (event.lofScore > 0) "%.2f".format(event.lofScore) else "N/A", Modifier.weight(1f), Secondary)
                MetricChip("Peak Accel", "%.3fg".format(event.peakAccel), Modifier.weight(1f), ChartYellow)
            }

            Text(
                "Contributors: ${event.contributingFeatures}",
                style = MaterialTheme.typography.bodySmall,
                color = Secondary
            )

            Text(
                "RMS:${"%.3f".format(event.rms)} | P2P:${"%.3f".format(event.peakToPeak)} | Energy:${"%.4f".format(event.signalEnergy)} | Kurt:${"%.2f".format(event.kurtosis)}",
                style = MaterialTheme.typography.labelSmall,
                color = OnSurfaceVariant,
                fontFamily = FontFamily.Monospace
            )

            Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                Text(
                    "${sdf.format(Date(event.windowStartMs))} • ${"%.1f".format(windowSec)}s • ${"%.1f".format(event.speed * 3.6)} km/h",
                    style = MaterialTheme.typography.labelSmall,
                    color = OnSurfaceVariant
                )
                if (event.latitude != 0.0 || event.longitude != 0.0) {
                    Text("${"%.4f".format(event.latitude)}, ${"%.4f".format(event.longitude)}", style = MaterialTheme.typography.labelSmall, color = ChartBlue)
                }
            }
        }
    }
}

@Composable
private fun KMeansClusteringTab(
    uiState: SensorUiState,
    selectedSession: String?,
    onRunClustering: (String?) -> Unit,
    onFindOptimalK: (String?) -> Unit,
    onSetK: (Int) -> Unit
) {
    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(14.dp)
    ) {
        Card(
            colors = CardDefaults.cardColors(containerColor = SurfaceVariant),
            shape = RoundedCornerShape(12.dp)
        ) {
            Column(modifier = Modifier.padding(16.dp)) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Text("K-Means++ Clusters (k)", style = MaterialTheme.typography.titleSmall, color = OnSurface)
                    Box(
                        modifier = Modifier.size(38.dp).clip(RoundedCornerShape(8.dp)).background(Primary),
                        contentAlignment = Alignment.Center
                    ) {
                        Text("${uiState.selectedK}", style = MaterialTheme.typography.titleMedium, color = OnPrimary, fontWeight = FontWeight.Bold)
                    }
                }
                Slider(
                    value = uiState.selectedK.toFloat(),
                    onValueChange = { onSetK(it.toInt()) },
                    valueRange = 2f..8f,
                    steps = 5
                )
            }
        }

        Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            OutlinedButton(
                onClick = { onFindOptimalK(selectedSession) },
                modifier = Modifier.weight(1f),
                enabled = !uiState.isRunningML && uiState.totalCount >= 6
            ) {
                Text("Auto k (Elbow)", color = Secondary)
            }
            Button(
                onClick = { onRunClustering(selectedSession) },
                modifier = Modifier.weight(1f),
                enabled = !uiState.isRunningML && uiState.totalCount >= uiState.selectedK
            ) {
                Text("Run K-Means")
            }
        }

        uiState.clusterResults.firstOrNull()?.let { result ->
            ClusterResultCard(result)
        }

        Spacer(Modifier.height(72.dp))
    }
}

@Composable
private fun ClusterResultCard(result: ClusterResult) {
    Card(
        modifier = Modifier.fillMaxWidth(),
        colors = CardDefaults.cardColors(containerColor = SurfaceVariant),
        shape = RoundedCornerShape(14.dp)
    ) {
        Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Text("Clustering Result — k=${result.k}", style = MaterialTheme.typography.titleMedium, color = OnSurface, fontWeight = FontWeight.Bold)
            Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                MetricChip("Points", "${result.totalPoints}", Modifier.weight(1f), Secondary)
                MetricChip("Iters", "${result.iterations}", Modifier.weight(1f), Tertiary)
                MetricChip("Silhouette", "%.3f".format(result.silhouetteScore), Modifier.weight(1f), ChartGreen)
            }
            val sizes = result.clusterSizes.split(",").mapNotNull { it.trim().toIntOrNull() }
            val total = sizes.sum().coerceAtLeast(1)
            sizes.forEachIndexed { i, size ->
                Row(modifier = Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                    Text("C$i", style = MaterialTheme.typography.labelSmall, color = OnSurfaceVariant, modifier = Modifier.width(24.dp))
                    LinearProgressIndicator(
                        progress = { size.toFloat() / total },
                        modifier = Modifier.weight(1f).height(6.dp).clip(RoundedCornerShape(3.dp)),
                        color = ClusterColors.getOrElse(i) { Primary },
                        trackColor = Surface
                    )
                    Spacer(Modifier.width(8.dp))
                    Text("$size", style = MaterialTheme.typography.labelSmall, color = OnSurfaceVariant)
                }
            }
            parseCentroids(result.centroidsJson).forEachIndexed { i, c ->
                Text(
                    "C$i -> ax:${"%.3f".format(c["ax"])} ay:${"%.3f".format(c["ay"])} az:${"%.3f".format(c["az"])} v:${"%.2f".format(c["speed"])}",
                    style = MaterialTheme.typography.labelSmall,
                    color = OnSurfaceVariant,
                    fontFamily = FontFamily.Monospace
                )
            }
        }
    }
}

@Composable
private fun MetricChip(label: String, value: String, modifier: Modifier, color: Color) {
    Card(modifier = modifier, colors = CardDefaults.cardColors(containerColor = Surface), shape = RoundedCornerShape(8.dp)) {
        Column(modifier = Modifier.padding(8.dp), horizontalAlignment = Alignment.CenterHorizontally) {
            Text(label, style = MaterialTheme.typography.labelSmall, color = OnSurfaceVariant)
            Text(value, style = MaterialTheme.typography.bodySmall, color = color, fontWeight = FontWeight.Bold)
        }
    }
}

private fun parseCentroids(json: String): List<Map<String, Double>> {
    return try {
        val arr = JSONArray(json)
        (0 until arr.length()).map { i ->
            val obj = arr.getJSONObject(i)
            mapOf(
                "ax" to obj.optDouble("ax", 0.0),
                "ay" to obj.optDouble("ay", 0.0),
                "az" to obj.optDouble("az", 0.0),
                "speed" to obj.optDouble("speed", 0.0)
            )
        }
    } catch (_: Exception) {
        emptyList()
    }
}
