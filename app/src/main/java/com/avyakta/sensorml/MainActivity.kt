package com.avyakta.sensorml

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.lifecycle.viewmodel.compose.viewModel
import androidx.navigation.NavDestination.Companion.hierarchy
import androidx.navigation.NavGraph.Companion.findStartDestination
import androidx.navigation.compose.NavHost
import androidx.navigation.compose.composable
import androidx.navigation.compose.currentBackStackEntryAsState
import androidx.navigation.compose.rememberNavController
import com.avyakta.sensorml.ui.screens.*
import com.avyakta.sensorml.ui.theme.AvyaktaTheme
import com.avyakta.sensorml.ui.viewmodel.SensorViewModel

sealed class Screen(val route: String, val label: String, val icon: ImageVector) {
    object Dashboard : Screen("dashboard", "Home", Icons.Default.Dashboard)
    object Record : Screen("record", "Record", Icons.Default.FiberManualRecord)
    object Manual : Screen("manual", "Manual", Icons.Default.EditNote)
    object Data : Screen("data", "Data", Icons.Default.Timeline)
    object ML : Screen("ml", "ML", Icons.Default.AutoGraph)
    object Import : Screen("import", "Import", Icons.Default.FileUpload)
}

val screens = listOf(
    Screen.Dashboard,
    Screen.Record,
    Screen.Manual,
    Screen.Data,
    Screen.ML,
    Screen.Import
)

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContent {
            AvyaktaTheme {
                AvyaktaApp()
            }
        }
    }
}

@Composable
fun AvyaktaApp() {
    val navController = rememberNavController()
    val viewModel: SensorViewModel = viewModel()
    val uiState by viewModel.uiState.collectAsState()
    val snackbarHostState = remember { SnackbarHostState() }

    LaunchedEffect(uiState.error) {
        uiState.error?.let { msg ->
            snackbarHostState.showSnackbar(msg)
            viewModel.clearError()
        }
    }

    LaunchedEffect(uiState.exportMessage) {
        uiState.exportMessage?.let { msg ->
            snackbarHostState.showSnackbar(msg)
            viewModel.clearExportMessage()
        }
    }

    fun navigateTop(route: String) {
        navController.navigate(route) {
            popUpTo(navController.graph.findStartDestination().id) {
                saveState = true
            }
            launchSingleTop = true
            restoreState = true
        }
    }

    Scaffold(
        modifier = Modifier.fillMaxSize(),
        snackbarHost = { SnackbarHost(snackbarHostState) },
        bottomBar = {
            NavigationBar(
                containerColor = com.avyakta.sensorml.ui.theme.Surface,
                contentColor = com.avyakta.sensorml.ui.theme.Primary
            ) {
                val navBackStackEntry by navController.currentBackStackEntryAsState()
                val currentDestination = navBackStackEntry?.destination
                screens.forEach { screen ->
                    val selected = currentDestination?.hierarchy?.any { it.route == screen.route } == true
                    NavigationBarItem(
                        icon = {
                            BadgedBox(
                                badge = {
                                    if (screen is Screen.Record && uiState.isRecording) {
                                        Badge(containerColor = com.avyakta.sensorml.ui.theme.Error)
                                    } else if (screen is Screen.ML && uiState.flaggedAnomalies.isNotEmpty()) {
                                        Badge(containerColor = com.avyakta.sensorml.ui.theme.Tertiary)
                                    }
                                }
                            ) {
                                Icon(screen.icon, contentDescription = screen.label)
                            }
                        },
                        label = { Text(screen.label, maxLines = 1) },
                        selected = selected,
                        onClick = { navigateTop(screen.route) },
                        colors = NavigationBarItemDefaults.colors(
                            selectedIconColor = com.avyakta.sensorml.ui.theme.Primary,
                            selectedTextColor = com.avyakta.sensorml.ui.theme.Primary,
                            unselectedIconColor = com.avyakta.sensorml.ui.theme.OnSurfaceVariant,
                            unselectedTextColor = com.avyakta.sensorml.ui.theme.OnSurfaceVariant,
                            indicatorColor = com.avyakta.sensorml.ui.theme.PrimaryContainer
                        )
                    )
                }
            }
        }
    ) { innerPadding ->
        NavHost(
            navController = navController,
            startDestination = Screen.Dashboard.route,
            modifier = Modifier.padding(innerPadding)
        ) {
            composable(Screen.Dashboard.route) {
                DashboardScreen(
                    uiState = uiState,
                    onNavigateToManual = { navigateTop(Screen.Manual.route) },
                    onNavigateToRecord = { navigateTop(Screen.Record.route) },
                    onNavigateToImport = { navigateTop(Screen.Import.route) },
                    onNavigateToML = {
                        viewModel.selectMlTab(0)
                        navigateTop(Screen.ML.route)
                    },
                    onNavigateToAnomalyResults = {
                        viewModel.selectMlTab(1)
                        navigateTop(Screen.ML.route)
                    },
                    onNavigateToData = { navigateTop(Screen.Data.route) }
                )
            }
            composable(Screen.Record.route) {
                RecordScreen(
                    uiState = uiState,
                    onStartRecording = { hz, v -> viewModel.startRecording(hz, v) },
                    onPauseRecording = { viewModel.pauseRecording() },
                    onResumeRecording = { viewModel.resumeRecording() },
                    onStopRecording = { viewModel.stopRecording() },
                    onRefreshGps = { viewModel.refreshGpsRegistration() },
                    onViewAnomalyResults = {
                        viewModel.selectMlTab(1)
                        navigateTop(Screen.ML.route)
                    },
                    onSampleRateChange = { hz -> viewModel.setSampleRate(hz) },
                    onVehicleTypeChange = { v -> viewModel.setVehicleType(v) }
                )
            }
            composable(Screen.Manual.route) {
                ManualEntryScreen(
                    uiState = uiState,
                    onNavigateToImport = { navigateTop(Screen.Import.route) },
                    onSaveManualReading = { id, ts, veh, spd, cond, anom, ax, ay, az, gx, gy, gz, mx, my, mz, lat, lon, notes ->
                        viewModel.saveManualReading(
                            existingId = id,
                            timestampMs = ts,
                            vehicleType = veh,
                            speed = spd,
                            roadCondition = cond,
                            observedAnomalyType = anom,
                            ax = ax, ay = ay, az = az,
                            gx = gx, gy = gy, gz = gz,
                            mx = mx, my = my, mz = mz,
                            lat = lat, lon = lon,
                            notes = notes
                        )
                    },
                    onDeleteReading = { viewModel.deleteReading(it) }
                )
            }
            composable(Screen.Data.route) {
                DataScreen(
                    uiState = uiState,
                    onDeleteReading = { viewModel.deleteReading(it) },
                    onDeleteSession = { viewModel.deleteSession(it) },
                    onExportCsv = { sid -> viewModel.exportSessionCsv(sid) },
                    onExportZip = { sid -> viewModel.exportSessionZip(sid) },
                    onRunMlOnSession = { sid ->
                        viewModel.trainAndRunAnomalyDetection(sid)
                        viewModel.selectMlTab(1)
                        navigateTop(Screen.ML.route)
                    }
                )
            }
            composable(Screen.ML.route) {
                MLScreen(
                    uiState = uiState,
                    onSelectMlTab = { tab -> viewModel.selectMlTab(tab) },
                    onTrainAndDetectAnomalies = { sid -> viewModel.trainAndRunAnomalyDetection(sid) },
                    onScoreWithSavedModel = { sid -> viewModel.scoreWithLatestModel(sid) },
                    onBenchmarkMendeley = { viewModel.importAndRateMendeleyBenchmark() },
                    onSetNTrees = { n -> viewModel.setNTrees(n) },
                    onSetWindowSize = { w -> viewModel.setWindowSize(w) },
                    onSetThreshold = { t -> viewModel.setAnomalyThreshold(t) },
                    onSetFeatureSchema = { s -> viewModel.setFeatureSchema(s) },
                    onSetConsensusMode = { m -> viewModel.setConsensusMode(m) },
                    onSetPrefixAdaptation = { en -> viewModel.setPrefixSessionAdaptation(en) },
                    onExportAnomaliesCsv = { viewModel.exportAnomaliesCsv() },
                    onExportExperimentJson = { viewModel.exportExperimentJson() },
                    onRunClustering = { sid -> viewModel.runKMeansClustering(sid) },
                    onFindOptimalK = { sid -> viewModel.findOptimalK(sid) },
                    onSetK = { k -> viewModel.setSelectedK(k) }
                )
            }
            composable(Screen.Import.route) {
                ImportScreen(
                    uiState = uiState,
                    onInspectUri = { uri -> viewModel.inspectDatasetUri(uri) },
                    onConfirmImport = { mapping -> viewModel.confirmImportWithMapping(mapping, autoRunMl = true) },
                    onStartRealtimeStream = { mapping -> viewModel.startRealtimeDatasetStream(mapping) },
                    onStartRealtimeSampleStream = { viewModel.startRealtimeSampleStream() },
                    onStopRealtimeStream = { viewModel.stopRealtimeStream() },
                    onSetStreamSpeed = { mult -> viewModel.setStreamSpeedMultiplier(mult) },
                    onCancelSchema = { viewModel.cancelSchemaPreview() },
                    onLoadSampleDataset = { viewModel.importBundledSampleDataset(autoRunMl = true) },
                    onBenchmarkMendeley = { viewModel.importAndRateMendeleyBenchmark() },
                    onClearAll = { viewModel.clearAllData() },
                    onClearImportStatus = { viewModel.clearImportStatus() }
                )
            }
        }
    }
}
