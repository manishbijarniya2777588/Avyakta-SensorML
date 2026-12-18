package com.avyakta.sensorml.data.model

import androidx.room.Entity
import androidx.room.PrimaryKey

@Entity(tableName = "cluster_results")
data class ClusterResult(
    @PrimaryKey(autoGenerate = true)
    val id: Long = 0,
    val sessionId: String = "",
    val createdAt: Long = System.currentTimeMillis(),
    val k: Int = 3,
    val totalPoints: Int = 0,
    val iterations: Int = 0,
    val inertia: Double = 0.0,
    val silhouetteScore: Double = 0.0,
    // Serialized centroid data as JSON string: [{"c0":v,"c1":v,...},...]
    val centroidsJson: String = "",
    // Cluster sizes as comma-separated ints
    val clusterSizes: String = "",
    val featureNames: String = "ax,ay,az,speed,altitude"
)
