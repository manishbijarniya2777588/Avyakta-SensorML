package com.avyakta.sensorml.data.db

import android.content.Context
import androidx.room.Database
import androidx.room.Room
import androidx.room.RoomDatabase
import com.avyakta.sensorml.data.model.AnomalyEvent
import com.avyakta.sensorml.data.model.ClusterResult
import com.avyakta.sensorml.data.model.RecordingSession
import com.avyakta.sensorml.data.model.SensorReading
import com.avyakta.sensorml.data.model.TrainedModelMetadata

@Database(
    entities = [
        SensorReading::class,
        ClusterResult::class,
        RecordingSession::class,
        AnomalyEvent::class,
        TrainedModelMetadata::class
    ],
    version = 3,
    exportSchema = false
)
abstract class AppDatabase : RoomDatabase() {
    abstract fun sensorReadingDao(): SensorReadingDao
    abstract fun clusterResultDao(): ClusterResultDao
    abstract fun recordingSessionDao(): RecordingSessionDao
    abstract fun anomalyEventDao(): AnomalyEventDao
    abstract fun trainedModelDao(): TrainedModelDao

    companion object {
        @Volatile
        private var INSTANCE: AppDatabase? = null

        fun getDatabase(context: Context): AppDatabase {
            return INSTANCE ?: synchronized(this) {
                val instance = Room.databaseBuilder(
                    context.applicationContext,
                    AppDatabase::class.java,
                    "avyakta_db"
                )
                    .fallbackToDestructiveMigration()
                    .build()
                INSTANCE = instance
                instance
            }
        }
    }
}
