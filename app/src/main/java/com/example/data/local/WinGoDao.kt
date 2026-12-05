package com.example.data.local

import androidx.room.Dao
import androidx.room.Insert
import androidx.room.OnConflictStrategy
import androidx.room.Query
import kotlinx.coroutines.flow.Flow

@Dao
interface WinGoDao {

  @Query("SELECT * FROM prediction_history ORDER BY periodNumber DESC LIMIT :limit")
  fun observePredictionHistory(limit: Int = 60): Flow<List<PredictionEntity>>

  @Query("SELECT * FROM prediction_history ORDER BY periodNumber DESC LIMIT :limit")
  suspend fun getPredictionHistorySnapshot(limit: Int = 60): List<PredictionEntity>

  @Query("SELECT * FROM prediction_history WHERE periodNumber = :periodNumber LIMIT 1")
  suspend fun getPredictionByPeriod(periodNumber: String): PredictionEntity?

  @Query("SELECT * FROM prediction_history WHERE outcome = 'PENDING'")
  suspend fun getPendingPredictions(): List<PredictionEntity>

  @Insert(onConflict = OnConflictStrategy.IGNORE)
  suspend fun insertPredictionIfAbsent(entity: PredictionEntity): Long

  @Query(
    """
    UPDATE prediction_history
    SET actualDigit = :actualDigit,
        actualSize = :actualSize,
        outcome = :outcome,
        settledAtMs = :settledAtMs
    WHERE periodNumber = :periodNumber
    """
  )
  suspend fun settlePrediction(
    periodNumber: String,
    actualDigit: Int,
    actualSize: String,
    outcome: String,
    settledAtMs: Long,
  )

  @Query("DELETE FROM prediction_history")
  suspend fun clearPredictionHistory()

  @Insert(onConflict = OnConflictStrategy.REPLACE)
  suspend fun upsertDraws(draws: List<DrawCacheEntity>)

  @Query("SELECT * FROM draw_cache ORDER BY issueNumber DESC LIMIT :limit")
  suspend fun getRecentDraws(limit: Int = 200): List<DrawCacheEntity>

  @Query("SELECT * FROM draw_cache ORDER BY issueNumber DESC LIMIT :limit")
  fun observeRecentDraws(limit: Int = 30): Flow<List<DrawCacheEntity>>

  @Query(
    """
    DELETE FROM draw_cache
    WHERE issueNumber NOT IN (
      SELECT issueNumber FROM draw_cache ORDER BY issueNumber DESC LIMIT 250
    )
    """
  )
  suspend fun pruneOldDraws()
}
