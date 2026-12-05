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

data class PatternInsight(
  val patternName: String,
  val actionLabel: String,
  val isBreakSignal: Boolean,
  val detail: String,
)

data class MartingaleStats(
  val currentLossStreak: Int = 0,
  val currentLevel: Int = 1,
  val maxLossStreak: Int = 0,
  val totalCycles: Int = 0,
  val cyclesWonWithinThree: Int = 0,
) {
  val withinThreeRatePercent: Int?
    get() = if (totalCycles > 0) ((cyclesWonWithinThree * 100.0) / totalCycles).toInt() else null

  companion object {
    fun fromHistoryNewestFirst(history: List<PredictionHistoryItem>): MartingaleStats {
      val settledChrono =
        history
          .filter { it.outcome == PredictionOutcome.WIN || it.outcome == PredictionOutcome.LOSE }
          .asReversed()

      if (settledChrono.isEmpty()) return MartingaleStats()

      var maxStreak = 0
      var runningLoss = 0
      var totalCycles = 0
      var wonWithinThree = 0

      for (item in settledChrono) {
        if (item.outcome == PredictionOutcome.WIN) {
          totalCycles++
          if (runningLoss <= 2) {
            wonWithinThree++
          }
          runningLoss = 0
        } else {
          runningLoss++
          if (runningLoss > maxStreak) {
            maxStreak = runningLoss
          }
        }
      }

      // If currently on an open loss streak >= 3, count it as a breached cycle in progress
      val openBreached = if (runningLoss >= 3) 1 else 0
      val level = (runningLoss + 1).coerceIn(1, 3)

      return MartingaleStats(
        currentLossStreak = runningLoss,
        currentLevel = level,
        maxLossStreak = maxStreak,
        totalCycles = totalCycles + openBreached,
        cyclesWonWithinThree = wonWithinThree,
      )
    }
  }
}

data class PredictionResult(
  val upcomingPeriod: String,
  val prediction: BigSmall,
  val accuracyPercent: Int,
  val bigProbability: Double,
  val factors: List<FactorScore>,
  val regimeTag: String,
  val patternInsight: PatternInsight? = null,
  val martingaleLevel: Int = 1,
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
  val martingaleStats: MartingaleStats = MartingaleStats(),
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
