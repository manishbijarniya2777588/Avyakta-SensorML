package com.avyakta.sensorml.data.db

import androidx.room.*
import com.avyakta.sensorml.data.model.ClusterResult
import kotlinx.coroutines.flow.Flow

@Dao
interface ClusterResultDao {

    @Insert(onConflict = OnConflictStrategy.REPLACE)
    suspend fun insert(result: ClusterResult): Long

    @Query("SELECT * FROM cluster_results ORDER BY createdAt DESC")
    fun getAllFlow(): Flow<List<ClusterResult>>

    @Query("SELECT * FROM cluster_results ORDER BY createdAt DESC LIMIT 1")
    suspend fun getLatest(): ClusterResult?

    @Query("DELETE FROM cluster_results")
    suspend fun deleteAll()

    @Query("SELECT COUNT(*) FROM cluster_results")
    fun getCount(): Flow<Int>
}
