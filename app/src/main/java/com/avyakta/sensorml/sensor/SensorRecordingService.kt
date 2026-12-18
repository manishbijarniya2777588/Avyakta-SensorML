package com.avyakta.sensorml.sensor

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.location.Location
import android.location.LocationListener
import android.location.LocationManager
import android.os.Build
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.os.PowerManager
import android.os.SystemClock
import androidx.core.app.NotificationCompat
import com.avyakta.sensorml.MainActivity
import com.avyakta.sensorml.R
import com.avyakta.sensorml.data.db.AppDatabase
import com.avyakta.sensorml.data.model.RecordingSession
import com.avyakta.sensorml.data.model.SensorReading
import com.avyakta.sensorml.data.repository.SensorRepository
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch
import java.io.BufferedWriter
import java.io.File
import java.io.FileWriter
import java.util.UUID
import kotlin.math.sqrt

data class HardwareSensorAvailability(
    val hasAccelerometer: Boolean = false,
    val hasLinearAcceleration: Boolean = false,
    val hasGyroscope: Boolean = false,
    val hasMagnetometer: Boolean = false,
    val hasRotationVector: Boolean = false,
    val hasGpsProvider: Boolean = false
) {
    fun summaryList(): List<String> = buildList {
        if (hasAccelerometer) add("Accelerometer")
        if (hasLinearAcceleration) add("Linear Accel")
        if (hasGyroscope) add("Gyroscope")
        if (hasMagnetometer) add("Magnetometer")
        if (hasRotationVector) add("Rotation Vector")
        if (hasGpsProvider) add("GPS")
    }
}

class SensorRecordingService : Service(), SensorEventListener, LocationListener {

    companion object {
        const val CHANNEL_ID = "avyakta_sensor_channel"
        const val NOTIFICATION_ID = 1001
        const val ACTION_START = "com.avyakta.sensorml.START_RECORDING"
        const val ACTION_PAUSE = "com.avyakta.sensorml.PAUSE_RECORDING"
        const val ACTION_RESUME = "com.avyakta.sensorml.RESUME_RECORDING"
        const val ACTION_STOP = "com.avyakta.sensorml.STOP_RECORDING"
        const val ACTION_REFRESH_GPS = "com.avyakta.sensorml.REFRESH_GPS"
        const val EXTRA_SESSION_ID = "session_id"
        const val EXTRA_SAMPLE_RATE_HZ = "sample_rate_hz"
        const val EXTRA_VEHICLE_TYPE = "vehicle_type"

        @Volatile var isRecording = false
        @Volatile var isPaused = false
        @Volatile var currentSessionId = ""
        @Volatile var readingCount = 0
        @Volatile var activeElapsedMs = 0L
        @Volatile var achievedRateHz = 0.0
        @Volatile var gpsActive = false
        @Volatile var gpsProviderStatus = "SEARCHING"

        @Volatile var latestAx = 0f
        @Volatile var latestAy = 0f
        @Volatile var latestAz = 0f
        @Volatile var latestLax = 0f
        @Volatile var latestLay = 0f
        @Volatile var latestLaz = 0f
        @Volatile var latestGx = 0f
        @Volatile var latestGy = 0f
        @Volatile var latestGz = 0f
        @Volatile var latestMx = 0f
        @Volatile var latestMy = 0f
        @Volatile var latestMz = 0f
        @Volatile var latestRvX = 0f
        @Volatile var latestRvY = 0f
        @Volatile var latestRvZ = 0f
        @Volatile var latestLat = 0.0
        @Volatile var latestLon = 0.0
        @Volatile var latestSpeed = 0.0
        @Volatile var latestAlt = 0.0

        fun detectHardware(context: Context): HardwareSensorAvailability {
            val sm = context.getSystemService(Context.SENSOR_SERVICE) as SensorManager
            val lm = context.getSystemService(Context.LOCATION_SERVICE) as LocationManager
            val hasGps = try {
                lm.allProviders.contains(LocationManager.GPS_PROVIDER)
            } catch (_: Exception) {
                false
            }
            return HardwareSensorAvailability(
                hasAccelerometer = sm.getDefaultSensor(Sensor.TYPE_ACCELEROMETER) != null,
                hasLinearAcceleration = sm.getDefaultSensor(Sensor.TYPE_LINEAR_ACCELERATION) != null,
                hasGyroscope = sm.getDefaultSensor(Sensor.TYPE_GYROSCOPE) != null,
                hasMagnetometer = sm.getDefaultSensor(Sensor.TYPE_MAGNETIC_FIELD) != null,
                hasRotationVector = sm.getDefaultSensor(Sensor.TYPE_ROTATION_VECTOR) != null,
                hasGpsProvider = hasGps
            )
        }
    }

    private lateinit var sensorManager: SensorManager
    private lateinit var locationManager: LocationManager
    private lateinit var repository: SensorRepository
    private val serviceScope = CoroutineScope(SupervisorJob() + Dispatchers.IO)

    private var wakeLock: PowerManager.WakeLock? = null
    private var streamWriter: BufferedWriter? = null
    private var streamFile: File? = null

    private var sessionId = ""
    private var vehicleType = "Car"
    private var requestedRateHz = 20
    private var sessionStartWallMs = 0L
    private var segmentStartMonoMs = 0L
    private var accumulatedActiveMs = 0L
    private var availableSensorsStr = ""

    private val saveIntervalMs get() = (1000.0 / requestedRateHz.coerceIn(1, 100)).toLong().coerceAtLeast(10L)

    // Latest raw hardware measurements
    private var accelX = 0f; private var accelY = 0f; private var accelZ = 0f
    private var linX = 0f; private var linY = 0f; private var linZ = 0f
    private var gyroX = 0f; private var gyroY = 0f; private var gyroZ = 0f
    private var magX = 0f; private var magY = 0f; private var magZ = 0f
    private var rvX = 0f; private var rvY = 0f; private var rvZ = 0f

    private var currentLat = 0.0
    private var currentLon = 0.0
    private var currentSpeed = 0.0
    private var currentAlt = 0.0

    // Measure actual hardware delivery rate (not fake claimed rate)
    private var accelCallbackCount = 0
    private var firstAccelMonoNs = 0L
    private var lastAccelMonoNs = 0L

    private val pendingBatch = mutableListOf<SensorReading>()
    private val handler = Handler(Looper.getMainLooper())
    private val samplingRunnable = object : Runnable {
        override fun run() {
            if (isRecording && !isPaused) {
                captureSample()
                handler.postDelayed(this, saveIntervalMs)
            }
        }
    }

    override fun onCreate() {
        super.onCreate()
        val db = AppDatabase.getDatabase(applicationContext)
        repository = SensorRepository(
            db.sensorReadingDao(),
            db.clusterResultDao(),
            db.recordingSessionDao(),
            db.anomalyEventDao(),
            db.trainedModelDao()
        )
        sensorManager = getSystemService(Context.SENSOR_SERVICE) as SensorManager
        locationManager = getSystemService(Context.LOCATION_SERVICE) as LocationManager
        createNotificationChannel()
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_START -> {
                sessionId = intent.getStringExtra(EXTRA_SESSION_ID) ?: "rec_${System.currentTimeMillis()}"
                requestedRateHz = intent.getIntExtra(EXTRA_SAMPLE_RATE_HZ, 20)
                vehicleType = intent.getStringExtra(EXTRA_VEHICLE_TYPE) ?: "Car"
                startRecording()
            }
            ACTION_PAUSE -> pauseRecording()
            ACTION_RESUME -> resumeRecording()
            ACTION_STOP -> stopRecording()
            ACTION_REFRESH_GPS -> if (isRecording && !isPaused) registerLocationUpdates()
        }
        return START_STICKY
    }

    private fun startRecording() {
        if (isRecording) return

        val hw = detectHardware(this)
        availableSensorsStr = hw.summaryList().joinToString(", ")

        isRecording = true
        isPaused = false
        currentSessionId = sessionId
        readingCount = 0
        accumulatedActiveMs = 0L
        activeElapsedMs = 0L
        achievedRateHz = 0.0
        gpsActive = false
        gpsProviderStatus = "SEARCHING"
        currentLat = 0.0
        currentLon = 0.0
        currentSpeed = 0.0
        currentAlt = 0.0
        latestLat = 0.0
        latestLon = 0.0
        latestSpeed = 0.0
        latestAlt = 0.0
        accelCallbackCount = 0
        firstAccelMonoNs = 0L
        lastAccelMonoNs = 0L
        sessionStartWallMs = System.currentTimeMillis()
        segmentStartMonoMs = SystemClock.elapsedRealtime()

        acquireWakeLock()
        openStreamFile()

        val notification = buildNotification("Recording active ($vehicleType)")
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            startForeground(NOTIFICATION_ID, notification, ServiceInfo.FOREGROUND_SERVICE_TYPE_LOCATION)
        } else {
            startForeground(NOTIFICATION_ID, notification)
        }

        serviceScope.launch {
            repository.upsertSession(
                RecordingSession(
                    sessionId = sessionId,
                    startTime = sessionStartWallMs,
                    deviceModel = "${Build.MANUFACTURER} ${Build.MODEL}",
                    androidVersion = "Android ${Build.VERSION.RELEASE} (API ${Build.VERSION.SDK_INT})",
                    availableSensors = availableSensorsStr,
                    requestedRateHz = requestedRateHz,
                    achievedRateHz = 0.0,
                    observationCount = 0,
                    hasGps = false,
                    vehicleType = vehicleType,
                    status = "RECORDING",
                    source = "sensor",
                    streamFilePath = streamFile?.absolutePath ?: ""
                )
            )
        }

        registerSensorsAndLocation()
        handler.post(samplingRunnable)
    }

    private fun pauseRecording() {
        if (!isRecording || isPaused) return
        isPaused = true
        accumulatedActiveMs += SystemClock.elapsedRealtime() - segmentStartMonoMs
        activeElapsedMs = accumulatedActiveMs
        handler.removeCallbacks(samplingRunnable)
        sensorManager.unregisterListener(this)
        try { locationManager.removeUpdates(this) } catch (_: Exception) {}
        flushPendingBatch()
        updateNotification("Paused — $readingCount observations")
        persistSessionStatus("PAUSED")
    }

    private fun resumeRecording() {
        if (!isRecording || !isPaused) return
        isPaused = false
        segmentStartMonoMs = SystemClock.elapsedRealtime()
        registerSensorsAndLocation()
        handler.post(samplingRunnable)
        updateNotification("Recording resumed ($vehicleType)")
        persistSessionStatus("RECORDING")
    }

    private fun stopRecording() {
        if (!isRecording) {
            stopSelf()
            return
        }
        if (!isPaused) {
            accumulatedActiveMs += SystemClock.elapsedRealtime() - segmentStartMonoMs
        }
        activeElapsedMs = accumulatedActiveMs
        isRecording = false
        isPaused = false

        handler.removeCallbacks(samplingRunnable)
        sensorManager.unregisterListener(this)
        try { locationManager.removeUpdates(this) } catch (_: Exception) {}

        flushPendingBatch()
        closeStreamFile()
        releaseWakeLock()

        val endWall = System.currentTimeMillis()
        val finalRate = computeAchievedRateHz()
        achievedRateHz = finalRate

        serviceScope.launch {
            repository.upsertSession(
                RecordingSession(
                    sessionId = sessionId,
                    startTime = sessionStartWallMs,
                    endTime = endWall,
                    deviceModel = "${Build.MANUFACTURER} ${Build.MODEL}",
                    androidVersion = "Android ${Build.VERSION.RELEASE} (API ${Build.VERSION.SDK_INT})",
                    availableSensors = availableSensorsStr,
                    requestedRateHz = requestedRateHz,
                    achievedRateHz = finalRate,
                    observationCount = readingCount,
                    hasGps = gpsActive,
                    vehicleType = vehicleType,
                    status = "STOPPED",
                    source = "sensor",
                    streamFilePath = streamFile?.absolutePath ?: ""
                )
            )
        }

        stopForeground(STOP_FOREGROUND_REMOVE)
        stopSelf()
    }

    private fun registerSensorsAndLocation() {
        val periodUs = (1_000_000 / requestedRateHz.coerceIn(1, 100)).coerceAtLeast(10_000)

        listOf(
            Sensor.TYPE_ACCELEROMETER,
            Sensor.TYPE_LINEAR_ACCELERATION,
            Sensor.TYPE_GYROSCOPE,
            Sensor.TYPE_MAGNETIC_FIELD,
            Sensor.TYPE_ROTATION_VECTOR
        ).forEach { type ->
            sensorManager.getDefaultSensor(type)?.let { sensor ->
                sensorManager.registerListener(this, sensor, periodUs)
            }
        }

        registerLocationUpdates()
    }

    private fun registerLocationUpdates() {
        try {
            val providers = buildList {
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                    add(LocationManager.FUSED_PROVIDER)
                }
                add(LocationManager.GPS_PROVIDER)
                add(LocationManager.NETWORK_PROVIDER)
                add(LocationManager.PASSIVE_PROVIDER)
            }

            // Seed immediately from the freshest last-known fix if available so coordinates start recording right away
            var bestLast: Location? = null
            for (p in providers) {
                try {
                    if (locationManager.allProviders.contains(p)) {
                        val loc = locationManager.getLastKnownLocation(p)
                        if (loc != null && (bestLast == null || loc.time > bestLast.time)) {
                            bestLast = loc
                        }
                    }
                } catch (_: Exception) {}
            }
            bestLast?.let { loc ->
                currentLat = loc.latitude
                currentLon = loc.longitude
                currentAlt = loc.altitude
                if (loc.hasSpeed()) currentSpeed = loc.speed.toDouble()
                latestLat = currentLat
                latestLon = currentLon
                latestAlt = currentAlt
                latestSpeed = currentSpeed
                gpsActive = (currentLat != 0.0 || currentLon != 0.0)
                if (gpsActive) gpsProviderStatus = "LAST FIX"
            }

            var anyRequested = false
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S &&
                locationManager.allProviders.contains(LocationManager.FUSED_PROVIDER)
            ) {
                locationManager.requestLocationUpdates(LocationManager.FUSED_PROVIDER, 500L, 0f, this, Looper.getMainLooper())
                anyRequested = true
            }
            if (locationManager.allProviders.contains(LocationManager.GPS_PROVIDER) &&
                locationManager.isProviderEnabled(LocationManager.GPS_PROVIDER)
            ) {
                locationManager.requestLocationUpdates(LocationManager.GPS_PROVIDER, 500L, 0f, this, Looper.getMainLooper())
                anyRequested = true
            }
            if (locationManager.allProviders.contains(LocationManager.NETWORK_PROVIDER) &&
                locationManager.isProviderEnabled(LocationManager.NETWORK_PROVIDER)
            ) {
                locationManager.requestLocationUpdates(LocationManager.NETWORK_PROVIDER, 1000L, 0f, this, Looper.getMainLooper())
                anyRequested = true
            }
            if (!anyRequested && !gpsActive) {
                gpsProviderStatus = "GPS OFF"
            }
        } catch (_: SecurityException) {
            gpsActive = false
            gpsProviderStatus = "NO PERM"
        }
    }

    private fun captureSample() {
        val wallMs = System.currentTimeMillis()
        val monoNs = SystemClock.elapsedRealtimeNanos()
        activeElapsedMs = accumulatedActiveMs + (SystemClock.elapsedRealtime() - segmentStartMonoMs)
        achievedRateHz = computeAchievedRateHz()

        val axG = accelX / SensorManager.GRAVITY_EARTH.toDouble()
        val ayG = accelY / SensorManager.GRAVITY_EARTH.toDouble()
        val azG = accelZ / SensorManager.GRAVITY_EARTH.toDouble()

        val laxG = linX / SensorManager.GRAVITY_EARTH.toDouble()
        val layG = linY / SensorManager.GRAVITY_EARTH.toDouble()
        val lazG = linZ / SensorManager.GRAVITY_EARTH.toDouble()

        val mag = sqrt(axG * axG + ayG * ayG + azG * azG)

        val reading = SensorReading(
            timestamp = wallMs,
            elapsedRealtimeNanos = monoNs,
            sessionId = sessionId,
            ax = axG,
            ay = ayG,
            az = azG,
            lax = laxG,
            lay = layG,
            laz = lazG,
            gx = gyroX.toDouble(),
            gy = gyroY.toDouble(),
            gz = gyroZ.toDouble(),
            mx = magX.toDouble(),
            my = magY.toDouble(),
            mz = magZ.toDouble(),
            rvX = rvX.toDouble(),
            rvY = rvY.toDouble(),
            rvZ = rvZ.toDouble(),
            latitude = currentLat,
            longitude = currentLon,
            speed = currentSpeed,
            altitude = currentAlt,
            accelMagnitude = mag,
            source = "sensor",
            vehicleType = vehicleType
        )

        latestAx = accelX; latestAy = accelY; latestAz = accelZ
        latestLax = linX; latestLay = linY; latestLaz = linZ
        latestGx = gyroX; latestGy = gyroY; latestGz = gyroZ
        latestMx = magX; latestMy = magY; latestMz = magZ
        latestRvX = rvX; latestRvY = rvY; latestRvZ = rvZ
        latestLat = currentLat; latestLon = currentLon
        latestSpeed = currentSpeed; latestAlt = currentAlt

        readingCount++
        writeCsvLine(reading)

        synchronized(pendingBatch) {
            pendingBatch.add(reading)
            if (pendingBatch.size >= 10) {
                val toInsert = pendingBatch.toList()
                pendingBatch.clear()
                serviceScope.launch { repository.insertReadings(toInsert) }
            }
        }

        if (readingCount % 25 == 0) {
            updateNotification("$readingCount pts • ${"%.1f".format(achievedRateHz)} Hz")
            persistSessionStatus("RECORDING")
        }
    }

    private fun flushPendingBatch() {
        synchronized(pendingBatch) {
            if (pendingBatch.isNotEmpty()) {
                val toInsert = pendingBatch.toList()
                pendingBatch.clear()
                serviceScope.launch { repository.insertReadings(toInsert) }
            }
        }
    }

    private fun persistSessionStatus(status: String) {
        val rate = computeAchievedRateHz()
        val count = readingCount
        serviceScope.launch {
            repository.upsertSession(
                RecordingSession(
                    sessionId = sessionId,
                    startTime = sessionStartWallMs,
                    endTime = if (status == "STOPPED") System.currentTimeMillis() else 0L,
                    deviceModel = "${Build.MANUFACTURER} ${Build.MODEL}",
                    androidVersion = "Android ${Build.VERSION.RELEASE} (API ${Build.VERSION.SDK_INT})",
                    availableSensors = availableSensorsStr,
                    requestedRateHz = requestedRateHz,
                    achievedRateHz = rate,
                    observationCount = count,
                    hasGps = gpsActive,
                    vehicleType = vehicleType,
                    status = status,
                    source = "sensor",
                    streamFilePath = streamFile?.absolutePath ?: ""
                )
            )
        }
    }

    private fun computeAchievedRateHz(): Double {
        if (accelCallbackCount >= 2 && lastAccelMonoNs > firstAccelMonoNs) {
            val dtSec = (lastAccelMonoNs - firstAccelMonoNs) / 1_000_000_000.0
            if (dtSec > 0.1) {
                return ((accelCallbackCount - 1) / dtSec)
            }
        }
        val activeSec = activeElapsedMs / 1000.0
        return if (activeSec > 0.2 && readingCount > 0) readingCount / activeSec else 0.0
    }

    private fun openStreamFile() {
        try {
            val dir = File(filesDir, "sessions").apply { mkdirs() }
            streamFile = File(dir, "$sessionId.csv")
            streamWriter = BufferedWriter(FileWriter(streamFile!!, false)).apply {
                appendLine("timestamp_ms,monotonic_ns,ax_g,ay_g,az_g,lax_g,lay_g,laz_g,gx,gy,gz,mx,my,mz,lat,lon,speed_ms,alt_m")
            }
        } catch (_: Exception) {
            streamWriter = null
        }
    }

    private fun writeCsvLine(r: SensorReading) {
        try {
            streamWriter?.appendLine(
                "${r.timestamp},${r.elapsedRealtimeNanos},${r.ax},${r.ay},${r.az}," +
                    "${r.lax},${r.lay},${r.laz},${r.gx},${r.gy},${r.gz}," +
                    "${r.mx},${r.my},${r.mz},${r.latitude},${r.longitude},${r.speed},${r.altitude}"
            )
        } catch (_: Exception) {
        }
    }

    private fun closeStreamFile() {
        try {
            streamWriter?.flush()
            streamWriter?.close()
            streamWriter = null
        } catch (_: Exception) {
        }
    }

    override fun onSensorChanged(event: SensorEvent?) {
        event ?: return
        when (event.sensor.type) {
            Sensor.TYPE_ACCELEROMETER -> {
                accelX = event.values[0]; accelY = event.values[1]; accelZ = event.values[2]
                if (firstAccelMonoNs == 0L) firstAccelMonoNs = event.timestamp
                lastAccelMonoNs = event.timestamp
                accelCallbackCount++
            }
            Sensor.TYPE_LINEAR_ACCELERATION -> {
                linX = event.values[0]; linY = event.values[1]; linZ = event.values[2]
            }
            Sensor.TYPE_GYROSCOPE -> {
                gyroX = event.values[0]; gyroY = event.values[1]; gyroZ = event.values[2]
            }
            Sensor.TYPE_MAGNETIC_FIELD -> {
                magX = event.values[0]; magY = event.values[1]; magZ = event.values[2]
            }
            Sensor.TYPE_ROTATION_VECTOR -> {
                rvX = event.values.getOrElse(0) { 0f }
                rvY = event.values.getOrElse(1) { 0f }
                rvZ = event.values.getOrElse(2) { 0f }
            }
        }
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) {}

    override fun onLocationChanged(location: Location) {
        currentLat = location.latitude
        currentLon = location.longitude
        currentSpeed = if (location.hasSpeed()) location.speed.toDouble() else currentSpeed
        currentAlt = if (location.hasAltitude()) location.altitude else currentAlt
        latestLat = currentLat
        latestLon = currentLon
        latestSpeed = currentSpeed
        latestAlt = currentAlt
        gpsActive = (currentLat != 0.0 || currentLon != 0.0)
        gpsProviderStatus = when (location.provider) {
            LocationManager.GPS_PROVIDER -> "GPS FIX"
            LocationManager.NETWORK_PROVIDER -> "NET FIX"
            else -> "FUSED FIX"
        }
    }

    private fun acquireWakeLock() {
        try {
            val pm = getSystemService(Context.POWER_SERVICE) as PowerManager
            wakeLock = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "Avyakta::SensorRecording").apply {
                acquire(60 * 60 * 1000L)
            }
        } catch (_: Exception) {}
    }

    private fun releaseWakeLock() {
        try {
            if (wakeLock?.isHeld == true) wakeLock?.release()
        } catch (_: Exception) {}
    }

    private fun buildNotification(text: String): Notification {
        val pendingIntent = PendingIntent.getActivity(
            this, 0,
            Intent(this, MainActivity::class.java),
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        )
        return NotificationCompat.Builder(this, CHANNEL_ID)
            .setContentTitle("Avyakta Sensor Recording")
            .setContentText(text)
            .setSmallIcon(android.R.drawable.ic_menu_compass)
            .setContentIntent(pendingIntent)
            .setOngoing(true)
            .build()
    }

    private fun updateNotification(text: String) {
        val manager = getSystemService(NotificationManager::class.java)
        manager.notify(NOTIFICATION_ID, buildNotification(text))
    }

    private fun createNotificationChannel() {
        val channel = NotificationChannel(
            CHANNEL_ID,
            getString(R.string.channel_name),
            NotificationManager.IMPORTANCE_LOW
        ).apply {
            description = getString(R.string.channel_description)
        }
        val manager = getSystemService(NotificationManager::class.java)
        manager.createNotificationChannel(channel)
    }

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onDestroy() {
        super.onDestroy()
        if (isRecording) stopRecording()
        serviceScope.cancel()
    }
}
