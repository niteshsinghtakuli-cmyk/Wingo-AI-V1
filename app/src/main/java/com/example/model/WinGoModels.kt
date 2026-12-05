package com.example.model

enum class BigSmall(val label: String, val shortCode: String) {
  BIG("BIG", "B"),
  SMALL("SMALL", "S");

  companion object {
    fun fromDigit(digit: Int): BigSmall = if (digit in 5..9) BIG else SMALL

    fun fromNameOrNull(value: String?): BigSmall? =
      when (value?.trim()?.uppercase()) {
        "BIG", "B" -> BIG
        "SMALL", "S" -> SMALL
        else -> null
      }
  }
}

enum class PredictionOutcome {
  PENDING,
  WIN,
  LOSE,
}

data class DrawResult(
  val issueNumber: String,
  val digit: Int,
  val size: BigSmall = BigSmall.fromDigit(digit),
  val rawColor: String? = null,
) {
  val shortPeriod: String
    get() = if (issueNumber.length > 5) issueNumber.takeLast(5) else issueNumber
}

data class FactorScore(
  val name: String,
  val bigProbability: Double,
  val weight: Double,
  val summary: String,
)

data class PredictionResult(
  val upcomingPeriod: String,
  val prediction: BigSmall,
  val accuracyPercent: Int,
  val bigProbability: Double,
  val factors: List<FactorScore>,
  val regimeTag: String,
  val sampleSize: Int,
  val generatedAtMs: Long,
)

data class PredictionHistoryItem(
  val periodNumber: String,
  val predicted: BigSmall,
  val accuracyPercent: Int,
  val actualDigit: Int?,
  val actualSize: BigSmall?,
  val outcome: PredictionOutcome,
  val createdAtMs: Long,
  val settledAtMs: Long?,
) {
  val shortPeriod: String
    get() = if (periodNumber.length > 5) periodNumber.takeLast(5) else periodNumber
}

enum class SyncPhase {
  CONNECTING,
  LIVE,
  SETTLING,
  RECONNECTING,
}

data class WinGoLiveState(
  val currentPrediction: PredictionResult? = null,
  val recentDraws: List<DrawResult> = emptyList(),
  val predictionHistory: List<PredictionHistoryItem> = emptyList(),
  val secondsRemaining: Int = 60,
  val syncPhase: SyncPhase = SyncPhase.CONNECTING,
  val lastUpdatedMs: Long? = null,
  val serverClockOffsetMs: Long = 0L,
  val errorMessage: String? = null,
  val isOverlayActive: Boolean = false,
) {
  val totalSettled: Int
    get() = predictionHistory.count { it.outcome == PredictionOutcome.WIN || it.outcome == PredictionOutcome.LOSE }

  val totalWins: Int
    get() = predictionHistory.count { it.outcome == PredictionOutcome.WIN }

  val winRatePercent: Int?
    get() = if (totalSettled > 0) ((totalWins * 100.0) / totalSettled).toInt() else null
}
