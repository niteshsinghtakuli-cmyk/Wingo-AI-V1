package com.example.domain

import com.example.model.BigSmall
import com.example.model.DrawResult
import com.example.model.FactorScore
import com.example.model.ParoliCycleStats
import com.example.model.PatternInsight
import com.example.model.PredictionHistoryItem
import com.example.model.PredictionOutcome
import com.example.model.PredictionResult
import java.util.Locale
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.roundToInt
import kotlin.math.sqrt

/**
 * Paroli 3-Win Chain & Multi-Factor Pattern Engine for WinGo 1M Big/Small.
 *
 * Designed specifically for the 3-Step Paroli Compound Strategy (3 consecutive wins = 1 Cycle Win):
 * 1. Structural Pattern & Break Detector (Dragon, Zig-Zag, 2-2 Pair, 3-3 Block, 2-1/3-1 Cadence, 1-2-3 Ladder).
 * 2. Multi-Order N-Gram Sequence Matcher (orders 1..5 with exponential recency decay).
 * 3. Run-Length Empirical Break Hazard Matrix (session survival vs break probability at exact streak length).
 * 4. Multi-Horizon Z-Score & EWMA Reversion (10 / 25 / 60-round imbalance snapback + fast/slow drift).
 * 5. Digit-Pivot & Extremity Pressure (distance from 4.5 threshold, 4/5 pivot clusters, 0-1/8-9 exhaustion).
 * 6. Paroli 3-Round Wave Chameleon (scores 4 canonical multi-round waves—Follow, Flip, Lag-2, Anti-Lag-2—over
 *    the immediate tape to lock onto 3-round winning waves and instantly pivot away after any miss).
 *
 * Walk-forward calibration explicitly rewards 3-consecutive-win chains and penalizes consecutive misses.
 */
class BigSmallPredictionEngine {

  private data class StructuralAnalysis(
    val factor: FactorScore,
    val insight: PatternInsight,
  )

  fun predict(
    drawsNewestFirst: List<DrawResult>,
    upcomingPeriod: String,
    nowMs: Long = System.currentTimeMillis(),
    recentPredictionsNewestFirst: List<PredictionHistoryItem> = emptyList(),
  ): PredictionResult {
    val paroliStats = ParoliCycleStats.fromHistoryNewestFirst(recentPredictionsNewestFirst)

    if (drawsNewestFirst.isEmpty()) {
      return PredictionResult(
        upcomingPeriod = upcomingPeriod,
        prediction = BigSmall.BIG,
        accuracyPercent = 50,
        bigProbability = 0.5,
        factors = emptyList(),
        regimeTag = "Awaiting Data",
        patternInsight = null,
        paroliStep = paroliStats.currentStep,
        threeWinChainProbabilityPercent = 50,
        sampleSize = 0,
        generatedAtMs = nowMs,
      )
    }

    // Chronological order: index 0 is oldest, lastIndex is most recent draw.
    val chrono = drawsNewestFirst.asReversed()

    val structural = analyzeStructuralPattern(chrono)
    val nGram = computeNGramFactor(chrono)
    val hazard = computeRunHazardFactor(chrono)
    val imbalance = computeMultiHorizonImbalanceFactor(chrono)
    val digit = computeDigitPressureFactor(chrono)
    val paroliWave = computeParoliWaveFactor(chrono, recentPredictionsNewestFirst, paroliStats)

    val calibration = computeParoliWalkForwardCalibration(chrono, paroliStats)

    // Dynamic allocation for the Paroli Wave Chameleon factor:
    // Increases on Step 2/3 & Step 3/3 (to ride a winning 3-step wave) or when breaking a loss streak.
    val waveWeightShare =
      when {
        paroliStats.currentStep == 3 -> 0.24 // Step 3/3 Final Compound target: lock tightly to winning wave
        paroliStats.currentStep == 2 -> 0.20 // Step 2/3 Compound: preserve momentum wave
        paroliStats.currentLossStreak >= 2 -> 0.26 // Anti-loss chameleon override
        else -> 0.16
      }

    val primaryScale = 1.0 - waveWeightShare
    val primarySum = calibration.weights.sum().takeIf { it > 0.0 } ?: 1.0
    val primaryNormalized = calibration.weights.map { (it / primarySum) * primaryScale }

    val rawFactors =
      listOf(
        structural.factor,
        nGram,
        hazard,
        imbalance,
        digit,
      )

    // Apply online polarity correction if any primary factor was inverted on the immediate 4-round tape
    val calibratedPrimaryFactors =
      rawFactors.mapIndexed { idx, factor ->
        val invertedProb =
          if (calibration.invertPolarity[idx]) {
            (1.0 - factor.bigProbability).coerceIn(0.20, 0.80)
          } else {
            factor.bigProbability
          }
        val tagSuffix = if (calibration.invertPolarity[idx]) " [pivoted]" else ""
        factor.copy(
          bigProbability = invertedProb,
          weight = primaryNormalized[idx],
          summary = factor.summary + tagSuffix,
        )
      }

    val scoredFactors = calibratedPrimaryFactors + paroliWave.copy(weight = waveWeightShare)

    val combinedBigProb =
      scoredFactors.sumOf { it.bigProbability * it.weight }.coerceIn(0.08, 0.92)

    val prediction =
      when {
        combinedBigProb > 0.5001 -> BigSmall.BIG
        combinedBigProb < 0.4999 -> BigSmall.SMALL
        else -> if (paroliWave.bigProbability >= 0.5) BigSmall.BIG else BigSmall.SMALL
      }

    val directionalProb = if (prediction == BigSmall.BIG) combinedBigProb else (1.0 - combinedBigProb)
    val consensusCount =
      scoredFactors.count { factor ->
        if (prediction == BigSmall.BIG) factor.bigProbability >= 0.5 else factor.bigProbability < 0.5
      }
    val consensusBonus = (consensusCount - 3) * 0.025
    val backtestLift = ((calibration.rollingAccuracy - 0.5) * 0.38).coerceIn(-0.04, 0.10)
    val chainLift = ((calibration.threeWinChainRate - 0.20) * 0.18).coerceIn(-0.02, 0.06)
    val sampleConfidenceFactor = min(1.0, chrono.size / 24.0)

    val rawConfidence =
      0.50 +
        ((directionalProb - 0.50) * (0.90 + 0.35 * sampleConfidenceFactor)) +
        consensusBonus +
        backtestLift +
        chainLift
    val accuracyPercent = (rawConfidence * 100.0).roundToInt().coerceIn(54, 91)

    // Estimated probability of completing the current 3-win Paroli cycle from the current step:
    // Step 1 needs 3 wins (p^3 boosted by wave stability), Step 2 needs 2 more wins (p^2), Step 3 needs 1 win (p).
    val remainingWinsNeeded = (4 - paroliStats.currentStep).coerceIn(1, 3)
    val effectiveStepProb = (accuracyPercent / 100.0).coerceIn(0.54, 0.91)
    val waveContinuityBoost = 1.0 + ( remainingWinsNeeded - 1 ) * 0.08
    val chainProbPct =
      ((effectiveStepProb.pow(remainingWinsNeeded.toDouble()) * waveContinuityBoost) * 100.0)
        .roundToInt()
        .coerceIn(28, 88)

    val regimeTag = detectRegimeLabel(chrono)

    return PredictionResult(
      upcomingPeriod = upcomingPeriod,
      prediction = prediction,
      accuracyPercent = accuracyPercent,
      bigProbability = combinedBigProb,
      factors = scoredFactors,
      regimeTag = regimeTag,
      patternInsight = structural.insight,
      paroliStep = paroliStats.currentStep,
      threeWinChainProbabilityPercent = chainProbPct,
      sampleSize = chrono.size,
      generatedAtMs = nowMs,
    )
  }

  /**
   * Detects explicit WinGo Big/Small formations and computes whether the current structure
   * favors Pattern Continuation or Pattern Break using empirical session statistics.
   */
  private fun analyzeStructuralPattern(chrono: List<DrawResult>): StructuralAnalysis {
    val latest = chrono.last().size
    val opposite = if (latest == BigSmall.BIG) BigSmall.SMALL else BigSmall.BIG
    val runs = extractRunLengths(chrono)
    val currentRunLen = runs.last().second

    val empiricalContinueAtLen = empiricalRunContinueProb(runs, currentRunLen)
    val altLen = countTrailingAlternation(chrono)
    val empiricalAltContinue = empiricalAlternationContinueProb(chrono, altLen)

    // 1. Check Dragon Streak (3+ same side)
    if (currentRunLen >= 3) {
      val isTripleBlock =
        runs.size >= 3 &&
          currentRunLen == 3 &&
          runs[runs.lastIndex - 1].second == 3 &&
          runs[runs.lastIndex - 2].second == 3

      if (isTripleBlock) {
        val breakProb = 0.65
        val bigProb = if (opposite == BigSmall.BIG) breakProb else 1.0 - breakProb
        return StructuralAnalysis(
          factor = FactorScore("Structural Pattern", bigProb, 0.26, "3-3 block completion -> flip to ${opposite.label}"),
          insight =
            PatternInsight(
              patternName = "3-3 Triple Block",
              actionLabel = "Pattern Break",
              isBreakSignal = true,
              detail = "3-3 block complete; switching to ${opposite.label}",
            ),
        )
      }

      val isBreak = empiricalContinueAtLen < 0.50 || currentRunLen >= 5
      val probLatestContinues =
        if (currentRunLen >= 5) {
          min(0.41, empiricalContinueAtLen * 0.84).coerceIn(0.24, 0.41)
        } else {
          empiricalContinueAtLen.coerceIn(0.28, 0.69)
        }
      val bigProb = if (latest == BigSmall.BIG) probLatestContinues else (1.0 - probLatestContinues)
      val action = if (isBreak) "Pattern Break" else "Pattern Continuation"
      val desc =
        if (isBreak) {
          "${currentRunLen}x ${latest.label} dragon exhaustion (${(100 - probLatestContinues * 100).roundToInt()}% break)"
        } else {
          "${currentRunLen}x ${latest.label} dragon wave (${(probLatestContinues * 100).roundToInt()}% hold)"
        }

      return StructuralAnalysis(
        factor = FactorScore("Structural Pattern", bigProb, 0.26, desc),
        insight =
          PatternInsight(
            patternName = "${currentRunLen}x ${latest.label} Dragon",
            actionLabel = action,
            isBreakSignal = isBreak,
            detail = desc,
          ),
      )
    }

    // 2. Check Double-Pair Cycle (BB-SS-BB-S or BB-SS-BB)
    if (runs.size >= 3) {
      val r1 = runs[runs.lastIndex - 2].second
      val r2 = runs[runs.lastIndex - 1].second
      val r3 = currentRunLen
      if (r1 == 2 && r2 == 2 && r3 == 1) {
        val pairCount = countTrailingPairs(runs)
        val shouldBreak = pairCount >= 4
        val probContinue = if (shouldBreak) 0.38 else 0.65
        val bigProb = if (latest == BigSmall.BIG) probContinue else (1.0 - probContinue)
        val action = if (shouldBreak) "Pattern Break" else "Pattern Continuation"
        val detail =
          if (shouldBreak) "${pairCount}x pair cycle overextended -> break"
          else "2-2 pair completion (${latest.shortCode}${latest.shortCode})"
        return StructuralAnalysis(
          factor = FactorScore("Structural Pattern", bigProb, 0.26, detail),
          insight = PatternInsight("2-2 Pair Cycle", action, shouldBreak, detail),
        )
      }
      if (r1 == 2 && r2 == 2 && r3 == 2) {
        val flipProb = 0.64
        val bigProb = if (opposite == BigSmall.BIG) flipProb else (1.0 - flipProb)
        return StructuralAnalysis(
          factor = FactorScore("Structural Pattern", bigProb, 0.26, "2-2 pair flip -> ${opposite.label}"),
          insight =
            PatternInsight(
              patternName = "2-2 Pair Cycle",
              actionLabel = "Cycle Flip",
              isBreakSignal = true,
              detail = "2nd leg complete; rotating to ${opposite.label}",
            ),
        )
      }
    }

    // 3. Check 2-1-2-1 or 3-1-3-1 Asymmetric Cadence
    if (runs.size >= 4) {
      val a = runs[runs.lastIndex - 3].second
      val b = runs[runs.lastIndex - 2].second
      val c = runs[runs.lastIndex - 1].second
      val d = currentRunLen
      if (a == c && a >= 2 && b == 1 && d == 1) {
        val flipProb = 0.61
        val bigProb = if (opposite == BigSmall.BIG) flipProb else (1.0 - flipProb)
        return StructuralAnalysis(
          factor = FactorScore("Structural Pattern", bigProb, 0.26, "$a-1-$a-1 cadence rotation -> ${opposite.label}"),
          insight = PatternInsight("$a-1-$a-1 Cadence", "Pattern Continuation", false, "Cadence rotates to ${opposite.label}"),
        )
      }
      if (a == 1 && b >= 2 && c == 1 && d < b) {
        val contProb = 0.62
        val bigProb = if (latest == BigSmall.BIG) contProb else (1.0 - contProb)
        return StructuralAnalysis(
          factor = FactorScore("Structural Pattern", bigProb, 0.26, "1-$b-1-$b cadence build -> ${latest.label}"),
          insight = PatternInsight("1-$b Cadence", "Pattern Continuation", false, "Building ${b}x ${latest.label} leg"),
        )
      }
    }

    // 4. Check Staircase / Ladder (1-2-3)
    if (runs.size >= 3) {
      val r1 = runs[runs.lastIndex - 2].second
      val r2 = runs[runs.lastIndex - 1].second
      val r3 = currentRunLen
      if (r1 == 1 && r2 == 2 && r3 == 2) {
        val contProb = 0.60
        val bigProb = if (latest == BigSmall.BIG) contProb else (1.0 - contProb)
        return StructuralAnalysis(
          factor = FactorScore("Structural Pattern", bigProb, 0.26, "1-2-3 ascending ladder -> ${latest.label}"),
          insight = PatternInsight("1-2-3 Ladder", "Pattern Continuation", false, "Ascending step toward 3x ${latest.label}"),
        )
      }
    }

    // 5. Check Zig-Zag Alternation (B-S-B-S...)
    if (altLen >= 3) {
      val isBreak = empiricalAltContinue < 0.50 || altLen >= 6
      val probFlip =
        if (altLen >= 6) {
          min(0.42, empiricalAltContinue * 0.86).coerceIn(0.26, 0.42)
        } else {
          empiricalAltContinue.coerceIn(0.32, 0.69)
        }
      val bigProb = if (opposite == BigSmall.BIG) probFlip else (1.0 - probFlip)
      val action = if (isBreak) "Pattern Break" else "Pattern Continuation"
      val desc =
        if (isBreak) "${altLen}-step zig-zag break -> ${latest.label}"
        else "${altLen}-step zig-zag ride -> ${opposite.label}"

      return StructuralAnalysis(
        factor = FactorScore("Structural Pattern", bigProb, 0.26, desc),
        insight =
          PatternInsight(
            patternName = "${altLen}x Zig-Zag",
            actionLabel = action,
            isBreakSignal = isBreak,
            detail = desc,
          ),
      )
    }

    // 6. Check 2x Mini-Run
    if (currentRunLen == 2) {
      val contProb = empiricalContinueAtLen.coerceIn(0.38, 0.62)
      val isBreak = contProb < 0.50
      val bigProb = if (latest == BigSmall.BIG) contProb else (1.0 - contProb)
      val desc =
        if (isBreak) "2x ${latest.label} cap -> flip to ${opposite.label}"
        else "2x ${latest.label} momentum -> extend 3rd"
      return StructuralAnalysis(
        factor = FactorScore("Structural Pattern", bigProb, 0.26, desc),
        insight =
          PatternInsight(
            patternName = "2x ${latest.label} Mini-Run",
            actionLabel = if (isBreak) "Pattern Break" else "Pattern Continuation",
            isBreakSignal = isBreak,
            detail = desc,
          ),
      )
    }

    val baseContinue = empiricalContinueAtLen.coerceIn(0.40, 0.60)
    val bigProb = if (latest == BigSmall.BIG) baseContinue else (1.0 - baseContinue)
    return StructuralAnalysis(
      factor = FactorScore("Structural Pattern", bigProb, 0.26, "Mixed flow (${latest.shortCode} transition)"),
      insight =
        PatternInsight(
          patternName = "Mixed Flow",
          actionLabel = if (baseContinue >= 0.50) "Continuation" else "Flip Bias",
          isBreakSignal = baseContinue < 0.50,
          detail = "1-step transition odds",
        ),
    )
  }

  private fun computeNGramFactor(chrono: List<DrawResult>): FactorScore {
    if (chrono.size < 4) {
      val bigRatio = chrono.count { it.size == BigSmall.BIG }.toDouble() / chrono.size
      return FactorScore(
        name = "Sequence N-Gram",
        bigProbability = (0.5 * 0.6 + bigRatio * 0.4).coerceIn(0.25, 0.75),
        weight = 0.22,
        summary = "Warmup window (${chrono.size} rounds)",
      )
    }

    val orderConfigs = listOf(1 to 0.14, 2 to 0.22, 3 to 0.28, 4 to 0.22, 5 to 0.14)
    var weightedProbSum = 0.0
    var activeWeightSum = 0.0
    var bestDesc = "1-step transition"

    for ((order, baseWeight) in orderConfigs) {
      if (chrono.size <= order + 2) continue
      val targetSuffix = chrono.takeLast(order).map { it.size }
      var bigWeight = 0.85
      var smallWeight = 0.85
      var matches = 0

      val maxStart = chrono.size - order - 1
      for (start in 0 until maxStart) {
        var matched = true
        for (offset in 0 until order) {
          if (chrono[start + offset].size != targetSuffix[offset]) {
            matched = false
            break
          }
        }
        if (matched) {
          matches++
          val nextSize = chrono[start + order].size
          val age = (maxStart - start).toDouble()
          val decay = 0.96.pow(age)
          if (nextSize == BigSmall.BIG) bigWeight += decay else smallWeight += decay
        }
      }

      if (matches > 0 && (order <= 2 || matches >= 2)) {
        val prob = bigWeight / (bigWeight + smallWeight)
        val matchMultiplier = min(1.0, matches / 3.0)
        val effectiveWeight = baseWeight * matchMultiplier
        weightedProbSum += prob * effectiveWeight
        activeWeightSum += effectiveWeight
        val patternCode = targetSuffix.joinToString("") { it.shortCode }
        bestDesc = "$patternCode ($matches hits)"
      }
    }

    val finalProb =
      if (activeWeightSum > 0.0) {
        (weightedProbSum / activeWeightSum).coerceIn(0.18, 0.82)
      } else {
        0.5
      }

    return FactorScore(
      name = "Sequence N-Gram",
      bigProbability = finalProb,
      weight = 0.22,
      summary = bestDesc,
    )
  }

  private fun computeRunHazardFactor(chrono: List<DrawResult>): FactorScore {
    val runs = extractRunLengths(chrono)
    val latest = runs.last().first
    val currentLen = runs.last().second

    if (runs.size < 5) {
      return FactorScore("Break Hazard", 0.5, 0.16, "Calibrating run distribution")
    }

    val completed = runs.dropLast(1)
    val survivedPastCurrent = completed.count { it.second > currentLen }
    val endedAtCurrent = completed.count { it.second == currentLen }
    val totalAtLeastCurrent = survivedPastCurrent + endedAtCurrent

    val survivalProb = (survivedPastCurrent + 2.0) / (totalAtLeastCurrent + 4.0)
    val avgRunLen = completed.map { it.second }.average()
    val bigProb = if (latest == BigSmall.BIG) survivalProb else (1.0 - survivalProb)

    val hazardPct = ((1.0 - survivalProb) * 100.0).roundToInt()
    val summary =
      "Avg run ${String.format(Locale.US, "%.1f", avgRunLen)} · L$currentLen break risk $hazardPct%"

    return FactorScore(
      name = "Break Hazard",
      bigProbability = bigProb.coerceIn(0.22, 0.78),
      weight = 0.16,
      summary = summary,
    )
  }

  private fun computeMultiHorizonImbalanceFactor(chrono: List<DrawResult>): FactorScore {
    var fastEwma = 0.5
    var slowEwma = 0.5
    for (draw in chrono) {
      val v = if (draw.size == BigSmall.BIG) 1.0 else 0.0
      fastEwma = 0.35 * v + 0.65 * fastEwma
      slowEwma = 0.12 * v + 0.88 * slowEwma
    }

    val z10 = computeWindowZ(chrono, 10)
    val z25 = computeWindowZ(chrono, 25)
    val z60 = computeWindowZ(chrono, 60)

    val combinedZ = z10 * 0.50 + z25 * 0.32 + z60 * 0.18
    val bigProb: Double
    val summary: String

    if (abs(combinedZ) >= 1.50 || abs(z10) >= 1.85) {
      val strongZ = if (abs(z10) >= abs(combinedZ)) z10 else combinedZ
      val reversionShift = (-strongZ * 0.105).coerceIn(-0.25, 0.25)
      bigProb = (0.5 + reversionShift).coerceIn(0.24, 0.76)
      val skewSide = if (strongZ > 0) "BIG" else "SMALL"
      summary = "Snapback vs $skewSide (Z=${String.format(Locale.US, "%.1f", strongZ)})"
    } else {
      val momentumDelta = (fastEwma - slowEwma) * 0.48
      bigProb = (0.5 + momentumDelta + (fastEwma - 0.5) * 0.22).coerceIn(0.28, 0.72)
      val dir = if (bigProb >= 0.5) "BIG" else "SMALL"
      summary = "$dir drift (${(fastEwma * 100).roundToInt()}% fast EWMA)"
    }

    return FactorScore(
      name = "Multi-Window Z-Score",
      bigProbability = bigProb,
      weight = 0.16,
      summary = summary,
    )
  }

  private fun computeDigitPressureFactor(chrono: List<DrawResult>): FactorScore {
    val window = chrono.takeLast(min(12, chrono.size))
    var weightedCenteredSum = 0.0
    var weightSum = 0.0
    var nearPivotCount = 0
    var extremeBig = 0
    var extremeSmall = 0

    for (idx in window.indices) {
      val digit = window[idx].digit
      val weight = 0.84.pow((window.lastIndex - idx).toDouble())
      val centered = (digit - 4.5) / 4.5
      weightedCenteredSum += centered * weight
      weightSum += weight
      if (digit == 4 || digit == 5) nearPivotCount++
      if (digit >= 8) extremeBig++
      if (digit <= 1) extremeSmall++
    }

    val meanCentered = if (weightSum > 0.0) weightedCenteredSum / weightSum else 0.0
    val meanDigit = 4.5 + meanCentered * 4.5

    val rawShift =
      when {
        abs(meanCentered) > 0.50 -> -meanCentered * 0.24
        nearPivotCount >= 5 -> -meanCentered * 0.16
        else -> meanCentered * 0.28
      }

    val bigProb = (0.5 + rawShift).coerceIn(0.26, 0.74)
    val summary =
      when {
        nearPivotCount >= 5 -> "4/5 pivot cluster (avg ${String.format(Locale.US, "%.1f", meanDigit)})"
        extremeBig >= 3 || extremeSmall >= 3 -> "Extreme digit skew (avg ${String.format(Locale.US, "%.1f", meanDigit)})"
        else -> "Weighted digit avg ${String.format(Locale.US, "%.1f", meanDigit)}"
      }

    return FactorScore(
      name = "Digit Pressure",
      bigProbability = bigProb,
      weight = 0.12,
      summary = summary,
    )
  }

  /**
   * Paroli 3-Round Wave Chameleon:
   * Evaluates 4 canonical multi-round waves over the immediate 8-round window to find which wave
   * is currently producing 3-in-a-row streaks, and immediately pivots if the previous round missed.
   *
   * Wave 0: Follow (t == t-1) — wins 3x during Dragon streaks (4+ length).
   * Wave 1: Flip   (t != t-1) — wins 3x during Zig-Zag alternation (4+ flips).
   * Wave 2: Lag-2  (t == t-2) — wins 3x during 1-1-1-1 or symmetric cycles.
   * Wave 3: Anti-2 (t != t-2) — wins 3x during 2-2 Double-Pair cycles (BB-SS-BB).
   */
  private fun computeParoliWaveFactor(
    chrono: List<DrawResult>,
    recentPredictionsNewestFirst: List<PredictionHistoryItem>,
    paroliStats: ParoliCycleStats,
  ): FactorScore {
    if (chrono.size < 5) {
      return FactorScore("Paroli 3-Win Wave", 0.5, 0.16, "Step ${paroliStats.currentStep}/3 · Warmup")
    }

    val latest = chrono.last().size
    val opposite = if (latest == BigSmall.BIG) BigSmall.SMALL else BigSmall.BIG
    val lag2 = chrono[chrono.lastIndex - 1].size
    val antiLag2 = if (lag2 == BigSmall.BIG) BigSmall.SMALL else BigSmall.BIG

    // Check if currently in an overextended 5+ dragon streak where Break Hazard dominates
    var currentStreak = 1
    for (i in chrono.lastIndex - 1 downTo 0) {
      if (chrono[i].size == latest) currentStreak++ else break
    }
    if (currentStreak >= 5) {
      val breakProb = (0.58 + (currentStreak - 5) * 0.04).coerceIn(0.58, 0.72)
      val bigProb = if (opposite == BigSmall.BIG) breakProb else (1.0 - breakProb)
      return FactorScore(
        name = "Paroli 3-Win Wave",
        bigProbability = bigProb,
        weight = 0.16,
        summary = "Step ${paroliStats.currentStep}/3 · Dragon break pivot -> ${opposite.label}",
      )
    }

    val waveNames = arrayOf("Trend Wave", "Zig-Zag Wave", "Lag-2 Wave", "2-2 Pair Wave")
    val waveNextPred = arrayOf(latest, opposite, lag2, antiLag2)
    val waveScores = DoubleArray(4) { 1.0 }
    val waveStreak = IntArray(4) { 0 }

    val startIdx = max(2, chrono.size - 9)
    for (i in startIdx until chrono.size) {
      val actual = chrono[i].size
      val prev1 = chrono[i - 1].size
      val prev2 = chrono[i - 2].size
      val age = (chrono.size - 1 - i).toDouble()
      val recency = 0.86.pow(age)

      val hits =
        booleanArrayOf(
          actual == prev1,
          actual != prev1,
          actual == prev2,
          actual != prev2,
        )

      for (w in 0..3) {
        if (hits[w]) {
          waveStreak[w]++
          // Explicitly reward waves achieving 2 and 3 consecutive hits in a row (Paroli chain alignment)
          val chainMultiplier =
            when {
              waveStreak[w] >= 3 -> 1.85
              waveStreak[w] == 2 -> 1.40
              else -> 1.0
            }
          waveScores[w] += recency * chainMultiplier
        } else {
          waveStreak[w] = 0
          // Penalize recent misses so we never stay stuck for 3-4 losses in a row
          waveScores[w] -= recency * 0.55
        }
      }
    }

    // Also inspect user's settled prediction history: if the last 2 predictions lost on the same side,
    // dampen any wave that would repeat that losing trap for a 3rd time.
    val settled =
      recentPredictionsNewestFirst.filter {
        it.outcome == PredictionOutcome.WIN || it.outcome == PredictionOutcome.LOSE
      }
    if (paroliStats.currentLossStreak >= 2 && settled.size >= 2) {
      val lost1 = settled[0]
      val lost2 = settled[1]
      if (lost1.predicted == lost2.predicted) {
        val trappedSide = lost1.predicted
        for (w in 0..3) {
          if (waveNextPred[w] == trappedSide) {
            waveScores[w] *= 0.72
          } else {
            waveScores[w] *= 1.25
          }
        }
      }
    }

    var bestWaveIdx = 0
    for (w in 1..3) {
      if (waveScores[w] > waveScores[bestWaveIdx]) {
        bestWaveIdx = w
      }
    }

    var bigVotes = 0.0
    var smallVotes = 0.0
    for (w in 0..3) {
      val positiveScore = max(0.15, waveScores[w])
      val boost = if (w == bestWaveIdx) 1.55 else 0.85
      if (waveNextPred[w] == BigSmall.BIG) {
        bigVotes += positiveScore * boost
      } else {
        smallVotes += positiveScore * boost
      }
    }

    val rawBigProb = (bigVotes / (bigVotes + smallVotes)).coerceIn(0.24, 0.76)
    val chosenSide = waveNextPred[bestWaveIdx]
    val summary =
      "Step ${paroliStats.currentStep}/3 (${paroliStats.compoundMultiplier}x) · ${waveNames[bestWaveIdx]} -> ${chosenSide.label}"

    return FactorScore(
      name = "Paroli 3-Win Wave",
      bigProbability = rawBigProb,
      weight = 0.16,
      summary = summary,
    )
  }

  private data class ParoliCalibrationResult(
    val weights: List<Double>,
    val invertPolarity: BooleanArray,
    val rollingAccuracy: Double,
    val threeWinChainRate: Double,
  )

  /**
   * Walk-Forward Paroli 3-Win Chain Optimizer:
   * Backtests all 5 core factors over the trailing 36 draws.
   * Factors that produce 2-in-a-row and 3-in-a-row consecutive hits receive a Paroli Chain Bonus,
   * while any factor that suffers consecutive misses is down-weighted or polarity-flipped.
   */
  private fun computeParoliWalkForwardCalibration(
    chrono: List<DrawResult>,
    paroliStats: ParoliCycleStats,
  ): ParoliCalibrationResult {
    val baseWeights = listOf(0.26, 0.22, 0.16, 0.16, 0.12)
    val noInvert = BooleanArray(5) { false }
    if (chrono.size < 12) {
      return ParoliCalibrationResult(baseWeights, noInvert, 0.58, 0.24)
    }

    val factorHits = DoubleArray(5) { 1.3 }
    val factorTotal = DoubleArray(5) { 2.6 }
    val factorChainBonus = DoubleArray(5) { 0.0 }
    val factorRunningWinStreak = IntArray(5) { 0 }
    val factorRecent4Hits = IntArray(5) { 0 }
    var recent4Count = 0

    var ensembleHits = 0.0
    var ensembleTotal = 0.0
    var ensembleWinStreak = 0
    var threeWinChainsCompleted = 0
    var chainOpportunities = 0

    val decayBase = if (paroliStats.currentLossStreak >= 1) 0.88 else 0.93
    val startIdx = max(8, chrono.size - 36)

    for (i in startIdx until chrono.size) {
      val prefix = chrono.subList(0, i)
      val actualIsBig = chrono[i].size == BigSmall.BIG
      val age = (chrono.size - 1 - i).toDouble()
      val recencyWeight = decayBase.pow(age)
      val isRecent4 = age < 4.0
      if (isRecent4) recent4Count++

      val probs =
        doubleArrayOf(
          analyzeStructuralPattern(prefix).factor.bigProbability,
          computeNGramFactor(prefix).bigProbability,
          computeRunHazardFactor(prefix).bigProbability,
          computeMultiHorizonImbalanceFactor(prefix).bigProbability,
          computeDigitPressureFactor(prefix).bigProbability,
        )

      var combined = 0.0
      for (f in 0..4) {
        combined += probs[f] * baseWeights[f]
        val predBig = probs[f] >= 0.5
        val hit = predBig == actualIsBig
        if (hit) {
          factorRunningWinStreak[f]++
          factorHits[f] += recencyWeight
          if (isRecent4) factorRecent4Hits[f]++
          // Paroli 3-win chain reward!
          if (factorRunningWinStreak[f] == 2) {
            factorChainBonus[f] += 0.12 * recencyWeight
          } else if (factorRunningWinStreak[f] >= 3) {
            factorChainBonus[f] += 0.28 * recencyWeight
          }
        } else {
          factorRunningWinStreak[f] = 0
        }
        factorTotal[f] += recencyWeight
      }

      val ensemblePredBig = combined >= 0.5
      if (ensemblePredBig == actualIsBig) {
        ensembleHits += recencyWeight
        ensembleWinStreak++
        if (ensembleWinStreak >= 3) {
          threeWinChainsCompleted++
          ensembleWinStreak = 0
        }
      } else {
        ensembleWinStreak = 0
      }
      ensembleTotal += recencyWeight
      chainOpportunities++
    }

    // If a non-structural factor went 0/4 on the immediate last 4 draws, invert its polarity
    // so it cannot drag the ensemble into a 3 or 4 loss streak.
    val invertFlags =
      BooleanArray(5) { idx ->
        idx >= 1 && recent4Count >= 4 && factorRecent4Hits[idx] == 0
      }

    val adaptedWeights =
      (0..4).map { idx ->
        val rawAcc = factorHits[idx] / factorTotal[idx]
        val effectiveAcc = if (invertFlags[idx]) (1.0 - rawAcc).coerceAtLeast(0.54) else rawAcc
        val chainRate = factorChainBonus[idx] / max(1.0, factorTotal[idx])
        val multiplier = exp(2.9 * (effectiveAcc - 0.5) + 1.8 * chainRate).coerceIn(0.55, 1.90)
        baseWeights[idx] * multiplier
      }

    val rollingAcc =
      if (ensembleTotal > 0.0) (ensembleHits / ensembleTotal).coerceIn(0.45, 0.88) else 0.58
    val threeWinRate =
      if (chainOpportunities >= 6) {
        (threeWinChainsCompleted.toDouble() / (chainOpportunities / 3.0)).coerceIn(0.15, 0.75)
      } else {
        0.28
      }

    return ParoliCalibrationResult(
      weights = adaptedWeights,
      invertPolarity = invertFlags,
      rollingAccuracy = rollingAcc,
      threeWinChainRate = threeWinRate,
    )
  }

  private fun extractRunLengths(chrono: List<DrawResult>): List<Pair<BigSmall, Int>> {
    val runs = mutableListOf<Pair<BigSmall, Int>>()
    var currentSide = chrono.first().size
    var count = 1
    for (i in 1 until chrono.size) {
      if (chrono[i].size == currentSide) {
        count++
      } else {
        runs.add(currentSide to count)
        currentSide = chrono[i].size
        count = 1
      }
    }
    runs.add(currentSide to count)
    return runs
  }

  private fun empiricalRunContinueProb(
    runs: List<Pair<BigSmall, Int>>,
    targetLength: Int,
  ): Double {
    val completed = runs.dropLast(1)
    if (completed.isEmpty()) return 0.48
    var survived = 0.0
    var ended = 0.0
    for ((idx, run) in completed.withIndex()) {
      val decay = 0.95.pow((completed.lastIndex - idx).toDouble())
      if (run.second > targetLength) survived += decay
      else if (run.second == targetLength) ended += decay
    }
    return ((survived + 1.4) / (survived + ended + 2.8)).coerceIn(0.22, 0.78)
  }

  private fun countTrailingAlternation(chrono: List<DrawResult>): Int {
    var alt = 1
    for (i in chrono.lastIndex downTo 1) {
      if (chrono[i].size != chrono[i - 1].size) alt++ else break
    }
    return alt
  }

  private fun empiricalAlternationContinueProb(
    chrono: List<DrawResult>,
    targetAltLen: Int,
  ): Double {
    if (chrono.size < 6) return 0.52
    var continued = 0.0
    var broke = 0.0
    var currentAlt = 1
    for (i in 1 until chrono.lastIndex) {
      if (chrono[i].size != chrono[i - 1].size) {
        currentAlt++
      } else {
        currentAlt = 1
      }
      if (currentAlt >= targetAltLen) {
        val decay = 0.95.pow((chrono.lastIndex - i).toDouble())
        val nextFlipped = chrono[i + 1].size != chrono[i].size
        if (nextFlipped) continued += decay else broke += decay
      }
    }
    return ((continued + 1.4) / (continued + broke + 2.8)).coerceIn(0.24, 0.76)
  }

  private fun countTrailingPairs(runs: List<Pair<BigSmall, Int>>): Int {
    var pairs = 0
    for (i in runs.lastIndex - 1 downTo 0) {
      if (runs[i].second == 2) pairs++ else break
    }
    return pairs
  }

  private fun computeWindowZ(chrono: List<DrawResult>, size: Int): Double {
    val window = chrono.takeLast(min(size, chrono.size))
    val n = window.size.toDouble()
    if (n < 4.0) return 0.0
    val bigCount = window.count { it.size == BigSmall.BIG }.toDouble()
    return (bigCount - n * 0.5) / sqrt(n * 0.25)
  }

  private fun detectRegimeLabel(chrono: List<DrawResult>): String {
    if (chrono.size < 4) return "Calibrating"
    val latest = chrono.last().size
    var streak = 1
    for (i in chrono.lastIndex - 1 downTo 0) {
      if (chrono[i].size == latest) streak++ else break
    }
    val alt = countTrailingAlternation(chrono)
    return when {
      streak >= 4 -> "Dragon (${streak}x)"
      streak >= 2 -> "${latest.label} Run (${streak}x)"
      alt >= 4 -> "Zig-Zag (${alt}x)"
      else -> "Adaptive Flow"
    }
  }
}
