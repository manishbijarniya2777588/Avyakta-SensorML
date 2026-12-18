package com.avyakta.sensorml.ui.screens

import android.Manifest
import android.os.Build
import androidx.compose.animation.core.*
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.scale
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import com.avyakta.sensorml.ui.theme.*
import com.avyakta.sensorml.ui.viewmodel.SensorUiState
import com.google.accompanist.permissions.ExperimentalPermissionsApi
import com.google.accompanist.permissions.isGranted
import com.google.accompanist.permissions.rememberMultiplePermissionsState

@OptIn(ExperimentalPermissionsApi::class)
@Composable
fun RecordScreen(
    uiState: SensorUiState,
    onStartRecording: (Int, String) -> Unit,
    onPauseRecording: () -> Unit,
    onResumeRecording: () -> Unit,
    onStopRecording: () -> Unit,
    onRefreshGps: () -> Unit,
    onViewAnomalyResults: () -> Unit,
    onSampleRateChange: (Int) -> Unit,
    onVehicleTypeChange: (String) -> Unit
) {
    val permissionsList = remember {
        buildList {
            add(Manifest.permission.ACCESS_FINE_LOCATION)
            add(Manifest.permission.ACCESS_COARSE_LOCATION)
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                add(Manifest.permission.POST_NOTIFICATIONS)
            }
        }
    }
    var pendingStartAfterPerm by remember { mutableStateOf(false) }
    val permissionState = rememberMultiplePermissionsState(permissionsList)
    val locationGranted = permissionState.permissions
        .any {
            (it.permission == Manifest.permission.ACCESS_FINE_LOCATION ||
                it.permission == Manifest.permission.ACCESS_COARSE_LOCATION) &&
                it.status.isGranted
        }

    LaunchedEffect(locationGranted) {
        if (locationGranted && uiState.isRecording) {
            onRefreshGps()
        }
        if (locationGranted && pendingStartAfterPerm && !uiState.isRecording) {
            pendingStartAfterPerm = false
            onStartRecording(uiState.sampleRateHz, uiState.selectedVehicleType)
        }
    }

    val hw = uiState.hardwareAvailability

    val infiniteTransition = rememberInfiniteTransition(label = "pulse")
    val pulseScale by infiniteTransition.animateFloat(
        initialValue = 1f,
        targetValue = if (uiState.isRecording && !uiState.isPaused) 1.15f else 1f,
        animationSpec = infiniteRepeatable(
            animation = tween(800, easing = FastOutSlowInEasing),
            repeatMode = RepeatMode.Reverse
        ),
        label = "pulse_scale"
    )

    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(Background)
            .verticalScroll(rememberScrollState())
            .padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(14.dp)
    ) {
        Text(
            text = "Automatic Sensor Recording",
            style = MaterialTheme.typography.headlineSmall,
            color = OnBackground,
            fontWeight = FontWeight.Bold
        )

        // Dynamic Hardware Sensor Availability
        Card(
            modifier = Modifier.fillMaxWidth(),
            colors = CardDefaults.cardColors(containerColor = SurfaceVariant),
            shape = RoundedCornerShape(14.dp)
        ) {
            Column(modifier = Modifier.padding(14.dp)) {
                Text("Hardware Sensor Availability", style = MaterialTheme.typography.labelMedium, color = OnSurfaceVariant)
                Spacer(Modifier.height(8.dp))
                Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                    SensorAvailBadge("Accel", hw.hasAccelerometer, Modifier.weight(1f))
                    SensorAvailBadge("LinAcc", hw.hasLinearAcceleration, Modifier.weight(1f))
                    SensorAvailBadge("Gyro", hw.hasGyroscope, Modifier.weight(1f))
                }
                Spacer(Modifier.height(6.dp))
                Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                    SensorAvailBadge("Mag", hw.hasMagnetometer, Modifier.weight(1f))
                    SensorAvailBadge("RotVec", hw.hasRotationVector, Modifier.weight(1f))
                    SensorAvailBadge("GPS", hw.hasGpsProvider && locationGranted, Modifier.weight(1f))
                }
            }
        }

        // Session & Status Summary Card
        Card(
            modifier = Modifier.fillMaxWidth(),
            colors = CardDefaults.cardColors(containerColor = SurfaceVariant),
            shape = RoundedCornerShape(14.dp)
        ) {
            Column(modifier = Modifier.padding(14.dp)) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    val dotColor = when {
                        uiState.isRecording && !uiState.isPaused -> ChartGreen
                        uiState.isRecording && uiState.isPaused -> ChartYellow
                        else -> OnSurfaceVariant
                    }
                    Box(modifier = Modifier.size(10.dp).clip(CircleShape).background(dotColor))
                    Spacer(Modifier.width(8.dp))
                    Text(
                        text = when {
                            uiState.isRecording && !uiState.isPaused -> "RECORDING"
                            uiState.isRecording && uiState.isPaused -> "PAUSED"
                            else -> "IDLE"
                        },
                        style = MaterialTheme.typography.labelLarge,
                        color = dotColor,
                        fontWeight = FontWeight.Bold
                    )
                    Spacer(Modifier.weight(1f))
                    Text(
                        text = formatElapsed(uiState.activeElapsedMs / 1000L),
                        style = MaterialTheme.typography.titleMedium,
                        color = Secondary,
                        fontWeight = FontWeight.Bold
                    )
                }
                Spacer(Modifier.height(8.dp))
                Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    SensorValueChip("Observations", "${uiState.liveObservationCount}", Modifier.weight(1f), Primary)
                    SensorValueChip("Achieved Hz", "${"%.1f".format(uiState.achievedRateHz)}", Modifier.weight(1f), ChartGreen)
                    val gpsBadgeText = when {
                        !locationGranted -> "NO PERM"
                        uiState.liveLat != 0.0 || uiState.liveLon != 0.0 -> uiState.gpsProviderStatus
                        else -> "SEARCHING"
                    }
                    val gpsBadgeColor = if (uiState.liveLat != 0.0 || uiState.liveLon != 0.0) ChartGreen else ChartYellow
                    SensorValueChip("GPS", gpsBadgeText, Modifier.weight(1f), gpsBadgeColor)
                }
            }
        }

        // Config when IDLE
        if (!uiState.isRecording) {
            Card(
                modifier = Modifier.fillMaxWidth(),
                colors = CardDefaults.cardColors(containerColor = SurfaceVariant),
                shape = RoundedCornerShape(14.dp)
            ) {
                Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                    Text("Vehicle Type", style = MaterialTheme.typography.labelMedium, color = OnSurfaceVariant)
                    Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                        listOf("Car", "Bike", "Auto", "Bus").forEach { v ->
                            FilterChip(
                                selected = uiState.selectedVehicleType == v,
                                onClick = { onVehicleTypeChange(v) },
                                label = { Text(v, style = MaterialTheme.typography.labelSmall) },
                                modifier = Modifier.weight(1f)
                            )
                        }
                    }
                    Text("Requested Sampling Rate", style = MaterialTheme.typography.labelMedium, color = OnSurfaceVariant)
                    Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                        listOf(5, 10, 20, 50).forEach { hz ->
                            FilterChip(
                                selected = uiState.sampleRateHz == hz,
                                onClick = { onSampleRateChange(hz) },
                                label = { Text("${hz}Hz") },
                                modifier = Modifier.weight(1f)
                            )
                        }
                    }
                }
            }
        }

        // Post-Recording Auto ML Summary Banner
        if (!uiState.isRecording && (uiState.isRunningML || uiState.lastFinishedSessionId != null)) {
            Card(
                modifier = Modifier.fillMaxWidth(),
                colors = CardDefaults.cardColors(containerColor = PrimaryContainer),
                shape = RoundedCornerShape(14.dp)
            ) {
                Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Icon(Icons.Default.Psychology, contentDescription = null, tint = Secondary)
                        Spacer(Modifier.width(8.dp))
                        Text(
                            if (uiState.isRunningML) "Running Isolation Forest ML..." else "Session ML Analysis Complete",
                            style = MaterialTheme.typography.titleSmall,
                            color = OnPrimaryContainer,
                            fontWeight = FontWeight.Bold
                        )
                    }
                    if (uiState.mlStatus.isNotBlank()) {
                        Text(uiState.mlStatus, style = MaterialTheme.typography.bodySmall, color = OnPrimaryContainer)
                    }
                    if (!uiState.isRunningML) {
                        Button(
                            onClick = onViewAnomalyResults,
                            modifier = Modifier.fillMaxWidth(),
                            colors = ButtonDefaults.buttonColors(containerColor = Secondary, contentColor = Color.Black)
                        ) {
                            Text("View Detected Anomalies (${uiState.flaggedAnomalies.size})", fontWeight = FontWeight.Bold)
                        }
                    }
                }
            }
        }

        // Controls: START / PAUSE / RESUME / STOP
        if (!uiState.isRecording) {
            Box(modifier = Modifier.fillMaxWidth().height(130.dp), contentAlignment = Alignment.Center) {
                Button(
                    onClick = {
                        if (!locationGranted) {
                            pendingStartAfterPerm = true
                            permissionState.launchMultiplePermissionRequest()
                        } else {
                            if (!permissionState.allPermissionsGranted) {
                                permissionState.launchMultiplePermissionRequest()
                            }
                            onStartRecording(uiState.sampleRateHz, uiState.selectedVehicleType)
                        }
                    },
                    modifier = Modifier.size(112.dp),
                    shape = CircleShape,
                    colors = ButtonDefaults.buttonColors(containerColor = Primary)
                ) {
                    Column(horizontalAlignment = Alignment.CenterHorizontally) {
                        Icon(Icons.Default.FiberManualRecord, contentDescription = null, modifier = Modifier.size(30.dp))
                        Text("START", style = MaterialTheme.typography.labelLarge, fontWeight = FontWeight.Bold)
                    }
                }
            }
        } else {
            Row(
                modifier = Modifier.fillMaxWidth().padding(vertical = 8.dp),
                horizontalArrangement = Arrangement.spacedBy(12.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                if (!uiState.isPaused) {
                    Button(
                        onClick = onPauseRecording,
                        modifier = Modifier.weight(1f).height(56.dp).scale(pulseScale.coerceAtMost(1.03f)),
                        shape = RoundedCornerShape(14.dp),
                        colors = ButtonDefaults.buttonColors(containerColor = ChartYellow, contentColor = Color.Black)
                    ) {
                        Icon(Icons.Default.Pause, contentDescription = null)
                        Spacer(Modifier.width(6.dp))
                        Text("PAUSE", fontWeight = FontWeight.Bold)
                    }
                } else {
                    Button(
                        onClick = onResumeRecording,
                        modifier = Modifier.weight(1f).height(56.dp),
                        shape = RoundedCornerShape(14.dp),
                        colors = ButtonDefaults.buttonColors(containerColor = ChartGreen, contentColor = Color.Black)
                    ) {
                        Icon(Icons.Default.PlayArrow, contentDescription = null)
                        Spacer(Modifier.width(6.dp))
                        Text("RESUME", fontWeight = FontWeight.Bold)
                    }
                }
                Button(
                    onClick = onStopRecording,
                    modifier = Modifier.weight(1f).height(56.dp),
                    shape = RoundedCornerShape(14.dp),
                    colors = ButtonDefaults.buttonColors(containerColor = Error)
                ) {
                    Icon(Icons.Default.Stop, contentDescription = null)
                    Spacer(Modifier.width(6.dp))
                    Text("STOP", fontWeight = FontWeight.Bold)
                }
            }
        }

        // Live Real-Time ML Anomaly Monitor
        if (uiState.isRecording) {
            val isAnom = uiState.liveAnomalyScore >= uiState.anomalyThreshold
            val mlColor = if (isAnom) Error else Secondary
            Card(
                modifier = Modifier.fillMaxWidth(),
                colors = CardDefaults.cardColors(containerColor = SurfaceVariant),
                border = BorderStroke(1.dp, mlColor.copy(alpha = 0.55f)),
                shape = RoundedCornerShape(14.dp)
            ) {
                Column(modifier = Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Icon(Icons.Default.Psychology, contentDescription = null, tint = mlColor, modifier = Modifier.size(18.dp))
                        Spacer(Modifier.width(6.dp))
                        Text("Live Isolation Forest ML", style = MaterialTheme.typography.labelMedium, color = mlColor, fontWeight = FontWeight.Bold)
                        Spacer(Modifier.weight(1f))
                        Text("Flagged: ${uiState.liveAnomaliesDetected}", style = MaterialTheme.typography.labelSmall, color = Tertiary, fontWeight = FontWeight.Bold)
                    }
                    Text(uiState.liveSurfaceStatus, style = MaterialTheme.typography.bodySmall, color = OnSurface, fontWeight = FontWeight.SemiBold)
                    Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        SensorValueChip("IF Score", "%.3f".format(uiState.liveAnomalyScore), Modifier.weight(1f), mlColor)
                        SensorValueChip("Window RMS", "%.3f".format(uiState.liveWindowRms), Modifier.weight(1f), ChartBlue)
                        SensorValueChip("Threshold", "%.2f".format(uiState.anomalyThreshold), Modifier.weight(1f), OnSurfaceVariant)
                    }
                }
            }
        }

        // Magnitude Bar
        val magnitude = uiState.liveMagnitude
        Card(
            modifier = Modifier.fillMaxWidth(),
            colors = CardDefaults.cardColors(containerColor = SurfaceVariant),
            shape = RoundedCornerShape(12.dp)
        ) {
            Column(modifier = Modifier.padding(12.dp)) {
                Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                    Text("Live Accel Magnitude", style = MaterialTheme.typography.labelMedium, color = OnSurfaceVariant)
                    Text("%.3f g".format(magnitude), style = MaterialTheme.typography.labelLarge, color = Secondary, fontWeight = FontWeight.Bold)
                }
                Spacer(Modifier.height(6.dp))
                LinearProgressIndicator(
                    progress = { (magnitude / 3f).coerceIn(0f, 1f) },
                    modifier = Modifier.fillMaxWidth().height(8.dp).clip(RoundedCornerShape(4.dp)),
                    color = when {
                        magnitude > 2f -> Error
                        magnitude > 1.5f -> ChartYellow
                        else -> ChartGreen
                    },
                    trackColor = Surface
                )
            }
        }

        // Live Sensor Monitor Grids
        SensorValueSection("Accelerometer (g)", Primary) {
            Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                SensorValueChip("Ax", "%.3f".format(uiState.liveAx), Modifier.weight(1f), ChartBlue)
                SensorValueChip("Ay", "%.3f".format(uiState.liveAy), Modifier.weight(1f), ChartGreen)
                SensorValueChip("Az", "%.3f".format(uiState.liveAz), Modifier.weight(1f), ChartYellow)
            }
        }

        if (hw.hasLinearAcceleration) {
            SensorValueSection("Linear Accelerometer (g)", ChartGreen) {
                Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    SensorValueChip("LAx", "%.3f".format(uiState.liveLax), Modifier.weight(1f), ChartBlue)
                    SensorValueChip("LAy", "%.3f".format(uiState.liveLay), Modifier.weight(1f), ChartGreen)
                    SensorValueChip("LAz", "%.3f".format(uiState.liveLaz), Modifier.weight(1f), ChartYellow)
                }
            }
        }

        SensorValueSection("Gyroscope (rad/s)", Secondary) {
            Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                SensorValueChip("Gx", "%.3f".format(uiState.liveGx), Modifier.weight(1f), ChartBlue)
                SensorValueChip("Gy", "%.3f".format(uiState.liveGy), Modifier.weight(1f), ChartGreen)
                SensorValueChip("Gz", "%.3f".format(uiState.liveGz), Modifier.weight(1f), ChartYellow)
            }
        }

        if (hw.hasMagnetometer) {
            SensorValueSection("Magnetometer (µT)", Cluster4) {
                Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    SensorValueChip("Mx", "%.1f".format(uiState.liveMx), Modifier.weight(1f), ChartBlue)
                    SensorValueChip("My", "%.1f".format(uiState.liveMy), Modifier.weight(1f), ChartGreen)
                    SensorValueChip("Mz", "%.1f".format(uiState.liveMz), Modifier.weight(1f), ChartYellow)
                }
            }
        }

        SensorValueSection("GPS Location & Speed", Tertiary) {
            Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                SensorValueChip("Lat", "%.5f".format(uiState.liveLat), Modifier.weight(1f), ChartBlue)
                SensorValueChip("Lon", "%.5f".format(uiState.liveLon), Modifier.weight(1f), ChartGreen)
            }
            Spacer(Modifier.height(6.dp))
            Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                SensorValueChip("Speed", "%.1f m/s".format(uiState.liveSpeed), Modifier.weight(1f), Cluster4)
                SensorValueChip("Alt", "%.1f m".format(uiState.liveAlt), Modifier.weight(1f), Cluster5)
            }
        }

        if (!locationGranted) {
            Card(
                modifier = Modifier.fillMaxWidth(),
                colors = CardDefaults.cardColors(containerColor = ErrorContainer),
                shape = RoundedCornerShape(12.dp)
            ) {
                Row(modifier = Modifier.padding(12.dp), verticalAlignment = Alignment.CenterVertically) {
                    Icon(Icons.Default.LocationOff, contentDescription = null, tint = Error)
                    Spacer(Modifier.width(8.dp))
                    Text(
                        "GPS permission not granted yet. Sensors still record offline; grant location permission for GPS coordinates.",
                        style = MaterialTheme.typography.bodySmall,
                        color = OnError,
                        modifier = Modifier.weight(1f)
                    )
                    TextButton(onClick = { permissionState.launchMultiplePermissionRequest() }) {
                        Text("Grant", color = Secondary)
                    }
                }
            }
        }

        Spacer(Modifier.height(72.dp))
    }
}

@Composable
private fun SensorAvailBadge(name: String, available: Boolean, modifier: Modifier) {
    val color = if (available) ChartGreen else Error
    Surface(
        modifier = modifier,
        color = color.copy(alpha = 0.12f),
        shape = RoundedCornerShape(8.dp),
        border = BorderStroke(1.dp, color.copy(alpha = 0.4f))
    ) {
        Row(
            modifier = Modifier.padding(horizontal = 8.dp, vertical = 6.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.Center
        ) {
            Icon(
                imageVector = if (available) Icons.Default.CheckCircle else Icons.Default.Cancel,
                contentDescription = null,
                tint = color,
                modifier = Modifier.size(14.dp)
            )
            Spacer(Modifier.width(4.dp))
            Text(name, style = MaterialTheme.typography.labelSmall, color = color, fontWeight = FontWeight.Bold)
        }
    }
}

@Composable
private fun SensorValueSection(title: String, color: Color, content: @Composable ColumnScope.() -> Unit) {
    Card(
        modifier = Modifier.fillMaxWidth(),
        colors = CardDefaults.cardColors(containerColor = SurfaceVariant),
        shape = RoundedCornerShape(12.dp)
    ) {
        Column(modifier = Modifier.padding(12.dp)) {
            Text(title, style = MaterialTheme.typography.labelMedium, color = color, fontWeight = FontWeight.Bold)
            Spacer(Modifier.height(8.dp))
            content()
        }
    }
}

@Composable
private fun SensorValueChip(label: String, value: String, modifier: Modifier = Modifier, color: Color = Primary) {
    Card(
        modifier = modifier,
        colors = CardDefaults.cardColors(containerColor = Surface),
        shape = RoundedCornerShape(8.dp)
    ) {
        Column(modifier = Modifier.padding(8.dp), horizontalAlignment = Alignment.CenterHorizontally) {
            Text(label, style = MaterialTheme.typography.labelSmall, color = OnSurfaceVariant)
            Text(value, style = MaterialTheme.typography.bodySmall, color = color, fontWeight = FontWeight.Bold)
        }
    }
}

private fun formatElapsed(seconds: Long): String {
    val h = seconds / 3600
    val m = (seconds % 3600) / 60
    val s = seconds % 60
    return if (h > 0) "%02d:%02d:%02d".format(h, m, s) else "%02d:%02d".format(m, s)
}
