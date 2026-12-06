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

enum class WinGoColor(val label: String) {
  GREEN("GREEN"),
  RED("RED");

  companion object {
    // In WinGo: 1, 3, 5, 7, 9 are Green (5 also Violet); 0, 2, 4, 6, 8 are Red (0 also Violet).
    fun primaryFromDigit(digit: Int): WinGoColor =
      if (digit % 2 == 1) GREEN else RED

    fun hasViolet(digit: Int): Boolean = digit == 0 || digit == 5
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
  val primaryColor: WinGoColor
    get() = WinGoColor.primaryFromDigit(digit)

  val hasViolet: Boolean
    get() = WinGoColor.hasViolet(digit)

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
 * Tracks 3-Step Paroli Compound Strategy across Sureshot predictions only
 * (Skips are never recorded and do not break or advance the Paroli chain).
 */
data class ParoliCycleStats(
  val currentStep: Int = 1,
  val currentWinChain: Int = 0,
  val completedThreeWinCycles: Int = 0,
  val totalCycleAttempts: Int = 0,
  val bestWinStreak: Int = 0,
  val currentLossStreak: Int = 0,
  val maxLossStreak: Int = 0,
  val numberHitsCount: Int = 0,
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
      var numberHits = 0

      val labels = HashMap<String, String>(settledChrono.size)
      val cycleWinners = HashSet<String>()

      for (item in settledChrono) {
        if (item.isNumberHit) {
          numberHits++
        }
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
            chainWins = 0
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

      val nextStep = (chainWins + 1).coerceIn(1, 3)
      for (item in history) {
        if (item.outcome == PredictionOutcome.PENDING) {
          labels[item.periodNumber] = "STEP $nextStep/3 SURESHOT"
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
        numberHitsCount = numberHits,
        stepLabelsByPeriod = labels,
        cycleWinPeriods = cycleWinners,
      )
    }
  }
}

data class PredictionResult(
  val upcomingPeriod: String,
  val isSureshot: Boolean = true,
  val skipReason: String? = null,
  val prediction: BigSmall,
  val predictedNumbers: List<Int> = emptyList(),
  val predictedColor: WinGoColor = WinGoColor.GREEN,
  val accuracyPercent: Int,
  val numberAccuracyPercent: Int = 68,
  val bigProbability: Double,
  val factors: List<FactorScore>,
  val regimeTag: String,
  val patternInsight: PatternInsight? = null,
  val paroliStep: Int = 1,
  val threeWinChainProbabilityPercent: Int = 55,
  val mlGeneration: Int = 1,
  val sampleSize: Int,
  val generatedAtMs: Long,
) {
  val formattedNumbers: String
    get() =
      if (predictedNumbers.isEmpty()) "--"
      else predictedNumbers.joinToString(" · ") { "#$it" }
}

data class PredictionHistoryItem(
  val periodNumber: String,
  val predicted: BigSmall,
  val predictedNumbers: List<Int> = emptyList(),
  val accuracyPercent: Int,
  val actualDigit: Int?,
  val actualSize: BigSmall?,
  val outcome: PredictionOutcome,
  val createdAtMs: Long,
  val settledAtMs: Long?,
) {
  val shortPeriod: String
    get() = if (periodNumber.length > 5) periodNumber.takeLast(5) else periodNumber

  val isNumberHit: Boolean
    get() = actualDigit != null && predictedNumbers.contains(actualDigit)

  val formattedNumbers: String
    get() =
      if (predictedNumbers.isEmpty()) "--"
      else predictedNumbers.joinToString(", ") { "#$it" }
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
  val sureshotSoundEnabled: Boolean = true,
) {
  val totalSettled: Int
    get() = predictionHistory.count { it.outcome == PredictionOutcome.WIN || it.outcome == PredictionOutcome.LOSE }

  val totalWins: Int
    get() = predictionHistory.count { it.outcome == PredictionOutcome.WIN }

  val winRatePercent: Int?
    get() = if (totalSettled > 0) ((totalWins * 100.0) / totalSettled).toInt() else null
}
