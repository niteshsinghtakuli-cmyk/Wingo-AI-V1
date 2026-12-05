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

/**
 * Tracks 3-Step Paroli Compound Strategy where 3 consecutive wins in a row
 * count as 1 completed Paroli Cycle Win (1x -> 2x -> 4x compound).
 */
data class ParoliCycleStats(
  val currentStep: Int = 1, // 1, 2, or 3 (Step in current 3-win Paroli cycle)
  val currentWinChain: Int = 0, // 0, 1, or 2 wins accumulated toward current 3-win target
  val completedThreeWinCycles: Int = 0, // Count of full 3-wins-in-a-row cycles achieved
  val totalCycleAttempts: Int = 0, // Completed 3-win cycles + broken attempts
  val bestWinStreak: Int = 0,
  val currentLossStreak: Int = 0,
  val maxLossStreak: Int = 0,
  val stepLabelsByPeriod: Map<String, String> = emptyMap(),
  val cycleWinPeriods: Set<String> = emptySet(),
) {
  val compoundMultiplier: Int
    get() =
      when (currentStep) {
        1 -> 1
        2 -> 2
        else -> 4
      }

  val cycleWinRatePercent: Int?
    get() =
      if (totalCycleAttempts > 0) {
        ((completedThreeWinCycles * 100.0) / totalCycleAttempts).toInt()
      } else {
        null
      }

  companion object {
    fun fromHistoryNewestFirst(history: List<PredictionHistoryItem>): ParoliCycleStats {
      val settledChrono =
        history
          .filter { it.outcome == PredictionOutcome.WIN || it.outcome == PredictionOutcome.LOSE }
          .asReversed()

      if (settledChrono.isEmpty()) return ParoliCycleStats()

      var chainWins = 0
      var completedCycles = 0
      var failedCycles = 0
      var runningWinStreak = 0
      var bestWinStreak = 0
      var runningLossStreak = 0
      var maxLossStreak = 0

      val labels = HashMap<String, String>(settledChrono.size)
      val cycleWinners = HashSet<String>()

      for (item in settledChrono) {
        val stepEnteringRound = chainWins + 1
        if (item.outcome == PredictionOutcome.WIN) {
          runningWinStreak++
          if (runningWinStreak > bestWinStreak) bestWinStreak = runningWinStreak
          runningLossStreak = 0
          chainWins++

          if (chainWins == 3) {
            completedCycles++
            labels[item.periodNumber] = "3/3 ★ CYCLE WIN"
            cycleWinners.add(item.periodNumber)
            chainWins = 0 // Reset for next 3-win Paroli cycle
          } else {
            labels[item.periodNumber] = "STEP $stepEnteringRound/3 WIN"
          }
        } else {
          runningLossStreak++
          if (runningLossStreak > maxLossStreak) maxLossStreak = runningLossStreak
          runningWinStreak = 0
          failedCycles++
          labels[item.periodNumber] = "STEP $stepEnteringRound/3 RESET"
          chainWins = 0
        }
      }

      // Label any pending round with the upcoming Paroli step
      val nextStep = (chainWins + 1).coerceIn(1, 3)
      for (item in history) {
        if (item.outcome == PredictionOutcome.PENDING) {
          labels[item.periodNumber] = "STEP $nextStep/3 LIVE"
        }
      }

      return ParoliCycleStats(
        currentStep = nextStep,
        currentWinChain = chainWins,
        completedThreeWinCycles = completedCycles,
        totalCycleAttempts = completedCycles + failedCycles,
        bestWinStreak = bestWinStreak,
        currentLossStreak = runningLossStreak,
        maxLossStreak = maxLossStreak,
        stepLabelsByPeriod = labels,
        cycleWinPeriods = cycleWinners,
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
  val paroliStep: Int = 1,
  val threeWinChainProbabilityPercent: Int = 55,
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
  val paroliStats: ParoliCycleStats = ParoliCycleStats(),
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
