package com.avyakta.sensorml.data.db

import androidx.room.*
import com.avyakta.sensorml.data.model.SensorReading
import kotlinx.coroutines.flow.Flow

@Dao
interface SensorReadingDao {

    @Insert(onConflict = OnConflictStrategy.REPLACE)
    suspend fun insert(reading: SensorReading): Long

    @Insert(onConflict = OnConflictStrategy.REPLACE)
    suspend fun insertAll(readings: List<SensorReading>)

    @Update
    suspend fun update(reading: SensorReading)

    @Delete
    suspend fun delete(reading: SensorReading)

    @Query("DELETE FROM sensor_readings WHERE id = :id")
    suspend fun deleteById(id: Long)

    @Query("SELECT * FROM sensor_readings ORDER BY timestamp DESC")
    fun getAllFlow(): Flow<List<SensorReading>>

    @Query("SELECT * FROM sensor_readings ORDER BY timestamp DESC LIMIT :limit")
    suspend fun getRecent(limit: Int): List<SensorReading>

    @Query("SELECT * FROM sensor_readings WHERE sessionId = :sessionId ORDER BY timestamp ASC")
    suspend fun getBySession(sessionId: String): List<SensorReading>

    @Query("SELECT * FROM sensor_readings WHERE sessionId = :sessionId ORDER BY timestamp ASC")
    fun getBySessionFlow(sessionId: String): Flow<List<SensorReading>>

    @Query("SELECT DISTINCT sessionId FROM sensor_readings ORDER BY sessionId DESC")
    fun getSessionIds(): Flow<List<String>>

    @Query("SELECT COUNT(*) FROM sensor_readings")
    fun getCount(): Flow<Int>

    @Query("SELECT COUNT(*) FROM sensor_readings WHERE sessionId = :sessionId")
    suspend fun getCountForSession(sessionId: String): Int

    @Query("UPDATE sensor_readings SET clusterId = :clusterId WHERE id = :id")
    suspend fun updateCluster(id: Long, clusterId: Int)

    @Query("UPDATE sensor_readings SET anomalyScore = :score WHERE id = :id")
    suspend fun updateAnomalyScore(id: Long, score: Double)

    @Query("SELECT * FROM sensor_readings WHERE id IN (:ids)")
    suspend fun getByIds(ids: List<Long>): List<SensorReading>

    @Query("SELECT * FROM sensor_readings WHERE source != 'manual' ORDER BY timestamp ASC")
    suspend fun getTimeSeriesReadings(): List<SensorReading>

    @Query("SELECT * FROM sensor_readings WHERE source = 'manual' ORDER BY timestamp DESC")
    fun getManualReadingsFlow(): Flow<List<SensorReading>>

    @Query("DELETE FROM sensor_readings WHERE sessionId = :sessionId")
    suspend fun deleteSession(sessionId: String)

    @Query("DELETE FROM sensor_readings")
    suspend fun deleteAll()

    @Query("SELECT * FROM sensor_readings ORDER BY timestamp DESC")
    suspend fun getAll(): List<SensorReading>
}
