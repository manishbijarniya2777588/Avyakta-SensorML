package com.avyakta.sensorml.ui.screens

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalFocusManager
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import com.avyakta.sensorml.data.model.SensorReading
import com.avyakta.sensorml.ui.theme.*
import com.avyakta.sensorml.ui.viewmodel.SensorUiState
import java.text.SimpleDateFormat
import java.util.*

@Composable
fun ManualEntryScreen(
    uiState: SensorUiState,
    onNavigateToImport: () -> Unit,
    onSaveManualReading: (
        existingId: Long,
        timestampMs: Long,
        vehicleType: String,
        speed: Double,
        roadCondition: String,
        observedAnomalyType: String,
        ax: Double, ay: Double, az: Double,
        gx: Double, gy: Double, gz: Double,
        mx: Double, my: Double, mz: Double,
        lat: Double, lon: Double,
        notes: String
    ) -> Unit,
    onDeleteReading: (SensorReading) -> Unit
) {
    val focusManager = LocalFocusManager.current

    var editingId by remember { mutableStateOf(0L) }
    var vehicleType by remember { mutableStateOf("Car") }
    var speedKmh by remember { mutableStateOf(30f) }
    var roadCondition by remember { mutableStateOf("Rough") }
    var observedAnomaly by remember { mutableStateOf("Pothole") }
    var attachLiveGps by remember { mutableStateOf(true) }
    var notes by remember { mutableStateOf("") }
    var showSuccess by remember { mutableStateOf(false) }

    fun loadForEdit(r: SensorReading) {
        editingId = r.id
        vehicleType = r.vehicleType.ifBlank { "Car" }
        speedKmh = (r.speed * 3.6).toFloat().coerceIn(0f, 120f)
        roadCondition = r.roadCondition.ifBlank { "Rough" }
        observedAnomaly = r.observedAnomalyType.ifBlank { "None" }
        notes = r.notes
    }

    fun resetForm() {
        editingId = 0L
        notes = ""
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
            Text(
                if (editingId > 0L) "Edit Road Report" else "Quick Road Observation",
                style = MaterialTheme.typography.headlineSmall,
                color = OnBackground,
                fontWeight = FontWeight.Bold,
                modifier = Modifier.weight(1f)
            )
            if (editingId > 0L) {
                TextButton(onClick = { resetForm() }) { Text("Cancel Edit") }
            }
        }

        // Practical redirection card for numeric sensor data -> CSV Import
        Card(
            modifier = Modifier.fillMaxWidth(),
            colors = CardDefaults.cardColors(containerColor = TertiaryContainer.copy(alpha = 0.45f)),
            border = BorderStroke(1.dp, Tertiary.copy(alpha = 0.55f)),
            shape = RoundedCornerShape(14.dp)
        ) {
            Row(modifier = Modifier.padding(14.dp), verticalAlignment = Alignment.CenterVertically) {
                Icon(Icons.Default.TableChart, contentDescription = null, tint = Tertiary, modifier = Modifier.size(26.dp))
                Spacer(Modifier.width(12.dp))
                Column(modifier = Modifier.weight(1f)) {
                    Text("Have Numeric Sensor Data?", style = MaterialTheme.typography.titleSmall, color = OnSurface, fontWeight = FontWeight.Bold)
                    Text(
                        "Import accelerometer, gyroscope, and GPS logs directly via CSV, TXT, JSON, or ZIP instead of typing numbers.",
                        style = MaterialTheme.typography.bodySmall,
                        color = OnSurfaceVariant
                    )
                }
                Spacer(Modifier.width(8.dp))
                Button(
                    onClick = onNavigateToImport,
                    colors = ButtonDefaults.buttonColors(containerColor = Tertiary),
                    contentPadding = PaddingValues(horizontal = 12.dp, vertical = 8.dp)
                ) {
                    Text("CSV Import", style = MaterialTheme.typography.labelSmall, fontWeight = FontWeight.Bold)
                }
            }
        }

        // Quick 3-Tap Human Field Report Card
        Card(
            modifier = Modifier.fillMaxWidth(),
            colors = CardDefaults.cardColors(containerColor = SurfaceVariant),
            shape = RoundedCornerShape(14.dp)
        ) {
            Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
                Text("Log Visual Road Condition (3-Tap Report)", style = MaterialTheme.typography.titleSmall, color = Secondary, fontWeight = FontWeight.Bold)

                Text("1. Vehicle Type", style = MaterialTheme.typography.labelMedium, color = OnSurfaceVariant)
                Row(modifier = Modifier.horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                    listOf("Car", "Bike", "Auto-Rickshaw", "Truck", "Bus").forEach { v ->
                        FilterChip(
                            selected = vehicleType == v,
                            onClick = { vehicleType = v },
                            label = { Text(v, style = MaterialTheme.typography.labelSmall) }
                        )
                    }
                }

                Text("2. Road Surface Condition", style = MaterialTheme.typography.labelMedium, color = OnSurfaceVariant)
                Row(modifier = Modifier.horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                    listOf("Smooth", "Rough", "Damaged", "Wet/Flooded", "Under Repair").forEach { cond ->
                        FilterChip(
                            selected = roadCondition == cond,
                            onClick = { roadCondition = cond },
                            label = { Text(cond, style = MaterialTheme.typography.labelSmall) }
                        )
                    }
                }

                Text("3. Observed Anomaly", style = MaterialTheme.typography.labelMedium, color = OnSurfaceVariant)
                Row(modifier = Modifier.horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                    listOf("Pothole", "Speed Bump", "Crack/Rut", "Manhole", "Unusual Vibration", "None").forEach { anom ->
                        FilterChip(
                            selected = observedAnomaly == anom,
                            onClick = { observedAnomaly = anom },
                            label = { Text(anom, style = MaterialTheme.typography.labelSmall) }
                        )
                    }
                }

                Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                    Text("Approx. Vehicle Speed", style = MaterialTheme.typography.labelMedium, color = OnSurfaceVariant)
                    Text("${speedKmh.toInt()} km/h", style = MaterialTheme.typography.labelLarge, color = Primary, fontWeight = FontWeight.Bold)
                }
                Slider(
                    value = speedKmh,
                    onValueChange = { speedKmh = it },
                    valueRange = 0f..120f
                )

                Row(verticalAlignment = Alignment.CenterVertically) {
                    Checkbox(checked = attachLiveGps, onCheckedChange = { attachLiveGps = it })
                    Column {
                        Text("Attach last known GPS if available", style = MaterialTheme.typography.bodySmall, color = OnSurface)
                        if (uiState.liveLat != 0.0 || uiState.liveLon != 0.0) {
                            Text("${"%.4f".format(uiState.liveLat)}, ${"%.4f".format(uiState.liveLon)}", style = MaterialTheme.typography.labelSmall, color = ChartBlue)
                        }
                    }
                }

                OutlinedTextField(
                    value = notes,
                    onValueChange = { notes = it },
                    label = { Text("Notes / Landmark (optional)") },
                    modifier = Modifier.fillMaxWidth(),
                    minLines = 2,
                    maxLines = 3,
                    colors = OutlinedTextFieldDefaults.colors(
                        focusedBorderColor = Primary,
                        unfocusedBorderColor = OnSurfaceVariant.copy(alpha = 0.5f),
                        focusedLabelColor = Primary,
                        unfocusedLabelColor = OnSurfaceVariant,
                        focusedTextColor = OnSurface,
                        unfocusedTextColor = OnSurface
                    )
                )

                Button(
                    onClick = {
                        focusManager.clearFocus()
                        val latV = if (attachLiveGps) uiState.liveLat else 0.0
                        val lonV = if (attachLiveGps) uiState.liveLon else 0.0
                        onSaveManualReading(
                            editingId,
                            System.currentTimeMillis(),
                            vehicleType,
                            speedKmh / 3.6,
                            roadCondition,
                            observedAnomaly,
                            0.0, 0.0, 0.0,
                            0.0, 0.0, 0.0,
                            0.0, 0.0, 0.0,
                            latV, lonV,
                            notes.trim()
                        )
                        resetForm()
                        showSuccess = true
                    },
                    modifier = Modifier.fillMaxWidth().height(50.dp),
                    shape = RoundedCornerShape(12.dp),
                    colors = ButtonDefaults.buttonColors(containerColor = Secondary, contentColor = Color.Black)
                ) {
                    Icon(if (editingId > 0L) Icons.Default.Save else Icons.Default.AddLocationAlt, contentDescription = null)
                    Spacer(Modifier.width(8.dp))
                    Text(
                        if (editingId > 0L) "Update Road Report" else "Save Road Report",
                        style = MaterialTheme.typography.titleMedium,
                        fontWeight = FontWeight.Bold
                    )
                }
            }
        }

        if (showSuccess) {
            LaunchedEffect(showSuccess) {
                kotlinx.coroutines.delay(2200)
                showSuccess = false
            }
            Card(
                modifier = Modifier.fillMaxWidth(),
                colors = CardDefaults.cardColors(containerColor = PrimaryContainer),
                shape = RoundedCornerShape(10.dp)
            ) {
                Row(modifier = Modifier.padding(12.dp), verticalAlignment = Alignment.CenterVertically) {
                    Icon(Icons.Default.CheckCircle, null, tint = ChartGreen)
                    Spacer(Modifier.width(8.dp))
                    Text("Manual road report saved (stored separately from ML detections).", style = MaterialTheme.typography.bodySmall, color = OnPrimaryContainer)
                }
            }
        }

        // Saved Manual Reports
        if (uiState.manualReadings.isNotEmpty()) {
            Text("Saved Manual Reports (${uiState.manualReadings.size})", style = MaterialTheme.typography.titleSmall, color = OnSurfaceVariant)
            val sdf = remember { SimpleDateFormat("MMM dd HH:mm", Locale.getDefault()) }
            uiState.manualReadings.take(15).forEach { r ->
                Card(
                    modifier = Modifier.fillMaxWidth(),
                    colors = CardDefaults.cardColors(containerColor = SurfaceVariant),
                    shape = RoundedCornerShape(10.dp)
                ) {
                    Row(modifier = Modifier.padding(12.dp), verticalAlignment = Alignment.CenterVertically) {
                        Column(modifier = Modifier.weight(1f)) {
                            Row(verticalAlignment = Alignment.CenterVertically) {
                                Box(
                                    modifier = Modifier
                                        .clip(RoundedCornerShape(4.dp))
                                        .background(SecondaryContainer)
                                        .padding(horizontal = 6.dp, vertical = 2.dp)
                                ) {
                                    Text("MANUAL REPORT", style = MaterialTheme.typography.labelSmall, color = Secondary, fontWeight = FontWeight.Bold)
                                }
                                Spacer(Modifier.width(6.dp))
                                Text(sdf.format(Date(r.timestamp)), style = MaterialTheme.typography.labelSmall, color = OnSurfaceVariant)
                            }
                            Spacer(Modifier.height(4.dp))
                            Text(
                                "${r.vehicleType} • ${r.roadCondition} • ${r.observedAnomalyType} • ${(r.speed * 3.6).toInt()} km/h",
                                style = MaterialTheme.typography.bodySmall,
                                color = OnSurface,
                                fontWeight = FontWeight.SemiBold
                            )
                            if (r.notes.isNotBlank()) {
                                Text(r.notes, style = MaterialTheme.typography.bodySmall, color = OnSurfaceVariant)
                            }
                        }
                        IconButton(onClick = { loadForEdit(r) }) {
                            Icon(Icons.Default.Edit, contentDescription = "Edit", tint = Secondary)
                        }
                        IconButton(onClick = { onDeleteReading(r) }) {
                            Icon(Icons.Default.DeleteOutline, contentDescription = "Delete", tint = Error)
                        }
                    }
                }
            }
        }

        Spacer(Modifier.height(72.dp))
    }
}
