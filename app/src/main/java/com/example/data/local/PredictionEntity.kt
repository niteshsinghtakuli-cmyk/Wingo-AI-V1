package com.example.data.local

import androidx.room.Entity
import androidx.room.PrimaryKey
import com.example.model.BigSmall
import com.example.model.DrawResult
import com.example.model.PredictionHistoryItem
import com.example.model.PredictionOutcome

@Entity(tableName = "prediction_history")
data class PredictionEntity(
  @PrimaryKey val periodNumber: String,
  val predicted: String,
  val predictedNumbersCsv: String = "",
  val accuracyPercent: Int,
  val actualDigit: Int? = null,
  val actualSize: String? = null,
  val outcome: String = PredictionOutcome.PENDING.name,
  val createdAtMs: Long,
  val settledAtMs: Long? = null,
) {
  fun toDomain(): PredictionHistoryItem {
    val parsedNumbers =
      predictedNumbersCsv
        .split(",")
        .mapNotNull { it.trim().toIntOrNull() }
        .filter { it in 0..9 }
    return PredictionHistoryItem(
      periodNumber = periodNumber,
      predicted = BigSmall.fromNameOrNull(predicted) ?: BigSmall.BIG,
      predictedNumbers = parsedNumbers,
      accuracyPercent = accuracyPercent,
      actualDigit = actualDigit,
      actualSize = BigSmall.fromNameOrNull(actualSize),
      outcome = runCatching { PredictionOutcome.valueOf(outcome) }.getOrDefault(PredictionOutcome.PENDING),
      createdAtMs = createdAtMs,
      settledAtMs = settledAtMs,
    )
  }
}

@Entity(tableName = "draw_cache")
data class DrawCacheEntity(
  @PrimaryKey val issueNumber: String,
  val digit: Int,
  val rawColor: String? = null,
  val fetchedAtMs: Long,
) {
  fun toDomain(): DrawResult =
    DrawResult(
      issueNumber = issueNumber,
      digit = digit,
      size = BigSmall.fromDigit(digit),
      rawColor = rawColor,
    )
}
