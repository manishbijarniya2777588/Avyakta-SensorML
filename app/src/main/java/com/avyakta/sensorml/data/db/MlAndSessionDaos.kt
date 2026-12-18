package com.avyakta.sensorml.data.db

import androidx.room.*
import com.avyakta.sensorml.data.model.AnomalyEvent
import com.avyakta.sensorml.data.model.RecordingSession
import com.avyakta.sensorml.data.model.TrainedModelMetadata
import kotlinx.coroutines.flow.Flow

@Dao
interface RecordingSessionDao {
    @Insert(onConflict = OnConflictStrategy.REPLACE)
    suspend fun upsert(session: RecordingSession)

    @Query("SELECT * FROM recording_sessions ORDER BY startTime DESC")
    fun getAllFlow(): Flow<List<RecordingSession>>

    @Query("SELECT * FROM recording_sessions WHERE sessionId = :sessionId LIMIT 1")
    suspend fun getById(sessionId: String): RecordingSession?

    @Query("DELETE FROM recording_sessions WHERE sessionId = :sessionId")
    suspend fun deleteById(sessionId: String)

    @Query("DELETE FROM recording_sessions")
    suspend fun deleteAll()
}

@Dao
interface AnomalyEventDao {
    @Insert(onConflict = OnConflictStrategy.REPLACE)
    suspend fun insert(event: AnomalyEvent): Long

    @Insert(onConflict = OnConflictStrategy.REPLACE)
    suspend fun insertAll(events: List<AnomalyEvent>)

    @Query("SELECT * FROM anomaly_events ORDER BY iforestScore DESC, windowStartMs DESC")
    fun getAllFlow(): Flow<List<AnomalyEvent>>

    @Query("SELECT * FROM anomaly_events WHERE isAnomaly = 1 ORDER BY iforestScore DESC")
    fun getFlaggedFlow(): Flow<List<AnomalyEvent>>

    @Query("SELECT * FROM anomaly_events WHERE sessionId = :sessionId ORDER BY windowStartMs ASC")
    suspend fun getBySession(sessionId: String): List<AnomalyEvent>

    @Query("DELETE FROM anomaly_events WHERE sessionId = :sessionId")
    suspend fun deleteBySession(sessionId: String)

    @Query("DELETE FROM anomaly_events")
    suspend fun deleteAll()
}

@Dao
interface TrainedModelDao {
    @Insert(onConflict = OnConflictStrategy.REPLACE)
    suspend fun upsert(model: TrainedModelMetadata)

    @Query("SELECT * FROM trained_models ORDER BY createdAt DESC")
    fun getAllFlow(): Flow<List<TrainedModelMetadata>>

    @Query("SELECT * FROM trained_models ORDER BY createdAt DESC LIMIT 1")
    suspend fun getLatest(): TrainedModelMetadata?

    @Query("DELETE FROM trained_models")
    suspend fun deleteAll()
}
