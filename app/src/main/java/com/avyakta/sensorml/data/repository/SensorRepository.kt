package com.avyakta.sensorml.data.repository

import com.avyakta.sensorml.data.db.AnomalyEventDao
import com.avyakta.sensorml.data.db.ClusterResultDao
import com.avyakta.sensorml.data.db.RecordingSessionDao
import com.avyakta.sensorml.data.db.SensorReadingDao
import com.avyakta.sensorml.data.db.TrainedModelDao
import com.avyakta.sensorml.data.model.AnomalyEvent
import com.avyakta.sensorml.data.model.ClusterResult
import com.avyakta.sensorml.data.model.RecordingSession
import com.avyakta.sensorml.data.model.SensorReading
import com.avyakta.sensorml.data.model.TrainedModelMetadata
import kotlinx.coroutines.flow.Flow

class SensorRepository(
    private val sensorReadingDao: SensorReadingDao,
    private val clusterResultDao: ClusterResultDao,
    private val recordingSessionDao: RecordingSessionDao,
    private val anomalyEventDao: AnomalyEventDao,
    private val trainedModelDao: TrainedModelDao
) {
    val allReadings: Flow<List<SensorReading>> = sensorReadingDao.getAllFlow()
    val manualReadings: Flow<List<SensorReading>> = sensorReadingDao.getManualReadingsFlow()
    val readingCount: Flow<Int> = sensorReadingDao.getCount()
    val sessionIds: Flow<List<String>> = sensorReadingDao.getSessionIds()
    val allClusterResults: Flow<List<ClusterResult>> = clusterResultDao.getAllFlow()
    val allSessions: Flow<List<RecordingSession>> = recordingSessionDao.getAllFlow()
    val allAnomalyEvents: Flow<List<AnomalyEvent>> = anomalyEventDao.getAllFlow()
    val flaggedAnomalies: Flow<List<AnomalyEvent>> = anomalyEventDao.getFlaggedFlow()
    val trainedModels: Flow<List<TrainedModelMetadata>> = trainedModelDao.getAllFlow()

    suspend fun insertReading(reading: SensorReading): Long = sensorReadingDao.insert(reading)
    suspend fun insertReadings(readings: List<SensorReading>) = sensorReadingDao.insertAll(readings)
    suspend fun updateReading(reading: SensorReading) = sensorReadingDao.update(reading)
    suspend fun deleteReading(reading: SensorReading) = sensorReadingDao.delete(reading)
    suspend fun getAllReadings(): List<SensorReading> = sensorReadingDao.getAll()
    suspend fun getTimeSeriesReadings(): List<SensorReading> = sensorReadingDao.getTimeSeriesReadings()
    suspend fun getReadingsBySession(sessionId: String): List<SensorReading> = sensorReadingDao.getBySession(sessionId)
    suspend fun updateClusterAssignment(id: Long, clusterId: Int) = sensorReadingDao.updateCluster(id, clusterId)
    suspend fun updateReadingAnomalyScore(id: Long, score: Double) = sensorReadingDao.updateAnomalyScore(id, score)
    suspend fun deleteSession(sessionId: String) {
        sensorReadingDao.deleteSession(sessionId)
        recordingSessionDao.deleteById(sessionId)
        anomalyEventDao.deleteBySession(sessionId)
    }

    suspend fun upsertSession(session: RecordingSession) = recordingSessionDao.upsert(session)
    suspend fun getSessionById(sessionId: String): RecordingSession? = recordingSessionDao.getById(sessionId)

    suspend fun insertAnomaly(event: AnomalyEvent): Long = anomalyEventDao.insert(event)

    suspend fun replaceAnomaliesForSession(sessionId: String?, events: List<AnomalyEvent>) {
        if (sessionId == null) {
            anomalyEventDao.deleteAll()
        } else {
            anomalyEventDao.deleteBySession(sessionId)
        }
        if (events.isNotEmpty()) {
            anomalyEventDao.insertAll(events)
        }
    }

    suspend fun upsertModel(metadata: TrainedModelMetadata) = trainedModelDao.upsert(metadata)
    suspend fun getLatestModel(): TrainedModelMetadata? = trainedModelDao.getLatest()

    suspend fun insertClusterResult(result: ClusterResult): Long = clusterResultDao.insert(result)

    suspend fun clearAllData() {
        sensorReadingDao.deleteAll()
        clusterResultDao.deleteAll()
        recordingSessionDao.deleteAll()
        anomalyEventDao.deleteAll()
        trainedModelDao.deleteAll()
    }
}
