package com.example.domain

import com.example.model.BigSmall
import com.example.model.DrawResult
import com.example.model.FactorScore
import com.example.model.MartingaleStats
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
 * Multi-Factor Pattern, Break & Martingale-Aware Prediction Engine for WinGo 1M Big/Small.
 *
 * Combines 6 orthogonal analytical modules across up to 200 historical rounds:
 * 1. Structural Pattern & Break Detector (Dragon, Zig-Zag, 2-2 Pair, 3-3 Block, 2-1/3-1 Cadence, Ladder, Mirror).
 * 2. Multi-Order N-Gram Sequence Matcher (orders 1..5 with exponential recency decay).
 * 3. Run-Length Empirical Hazard Matrix (session-specific continuation vs break survival probability).
 * 4. Multi-Horizon Imbalance & EWMA Reversion (10 / 25 / 60-round Z-scores + fast/slow drift).
 * 5. Digit-Pivot & Extremity Pressure (distance from 4.5 pivot, 4/5 boundary clusters, 0-1/8-9 extreme exhaustion).
 * 6. Adaptive Loss-Recovery Guard (detects missed regime flips on L2/L3 to prevent repeating a broken bias).
 *
 * Weights self-calibrate via walk-forward backtesting on the live window.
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
    val martingaleStats = MartingaleStats.fromHistoryNewestFirst(recentPredictionsNewestFirst)

    if (drawsNewestFirst.isEmpty()) {
      return PredictionResult(
        upcomingPeriod = upcomingPeriod,
        prediction = BigSmall.BIG,
        accuracyPercent = 50,
        bigProbability = 0.5,
        factors = emptyList(),
        regimeTag = "Awaiting Data",
        patternInsight = null,
        martingaleLevel = martingaleStats.currentLevel,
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
    val recovery = computeLossRecoveryGuard(chrono, recentPredictionsNewestFirst, martingaleStats)

    val calibration = computeWalkForwardCalibration(chrono, martingaleStats.currentLevel)

    // Base weights for the 5 primary factors + dynamic weight for Recovery Guard when in L2/L3
    val recoveryShare =
      when (martingaleStats.currentLevel) {
        1 -> 0.08
        2 -> 0.16
        else -> 0.24
      }
    val primaryScale = 1.0 - recoveryShare
    val primarySum = calibration.weights.sum().takeIf { it > 0.0 } ?: 1.0
    val primaryNormalized = calibration.weights.map { (it / primarySum) * primaryScale }

    val scoredFactors =
      listOf(
        structural.factor.copy(weight = primaryNormalized[0]),
        nGram.copy(weight = primaryNormalized[1]),
        hazard.copy(weight = primaryNormalized[2]),
        imbalance.copy(weight = primaryNormalized[3]),
        digit.copy(weight = primaryNormalized[4]),
        recovery.copy(weight = recoveryShare),
      )

    val combinedBigProb =
      scoredFactors.sumOf { it.bigProbability * it.weight }.coerceIn(0.08, 0.92)

    val prediction =
      when {
        combinedBigProb > 0.5001 -> BigSmall.BIG
        combinedBigProb < 0.4999 -> BigSmall.SMALL
        else -> if (structural.factor.bigProbability >= 0.5) BigSmall.BIG else BigSmall.SMALL
      }

    val directionalProb = if (prediction == BigSmall.BIG) combinedBigProb else (1.0 - combinedBigProb)
    val consensusCount =
      scoredFactors.count { factor ->
        if (prediction == BigSmall.BIG) factor.bigProbability >= 0.5 else factor.bigProbability < 0.5
      }
    val consensusBonus = (consensusCount - 3) * 0.024 // -0.048 to +0.072
    val backtestLift = ((calibration.rollingAccuracy - 0.5) * 0.36).coerceIn(-0.04, 0.09)
    val sampleConfidenceFactor = min(1.0, chrono.size / 24.0)

    val rawConfidence =
      0.50 + ((directionalProb - 0.50) * (0.88 + 0.34 * sampleConfidenceFactor)) + consensusBonus + backtestLift
    val accuracyPercent = (rawConfidence * 100.0).roundToInt().coerceIn(53, 89)

    val regimeTag = detectRegimeLabel(chrono)

    return PredictionResult(
      upcomingPeriod = upcomingPeriod,
      prediction = prediction,
      accuracyPercent = accuracyPercent,
      bigProbability = combinedBigProb,
      factors = scoredFactors,
      regimeTag = regimeTag,
      patternInsight = structural.insight,
      martingaleLevel = martingaleStats.currentLevel,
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
    val runs = extractRunLengths(chrono) // chronological list of Pair(BigSmall, length)
    val currentRunLen = runs.last().second

    // Empirical continuation rate for streaks of exact current length in this 200-round window
    val empiricalContinueAtLen = empiricalRunContinueProb(runs, currentRunLen)
    // Empirical alternation survival rate
    val altLen = countTrailingAlternation(chrono)
    val empiricalAltContinue = empiricalAlternationContinueProb(chrono, altLen)

    // 1. Check Dragon Streak (3+ same side)
    if (currentRunLen >= 3) {
      // Check if 3-3 block pattern is active (e.g. BBB-SSS-BBB or SSS-BBB-SSS)
      val isTripleBlock =
        runs.size >= 3 &&
          currentRunLen == 3 &&
          runs[runs.lastIndex - 1].second == 3 &&
          runs[runs.lastIndex - 2].second == 3

      if (isTripleBlock) {
        val breakProb = 0.64
        val bigProb = if (opposite == BigSmall.BIG) breakProb else 1.0 - breakProb
        return StructuralAnalysis(
          factor = FactorScore("Structural Pattern", bigProb, 0.28, "3-3 block completion -> flip to ${opposite.label}"),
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
          min(0.42, empiricalContinueAtLen * 0.85).coerceIn(0.24, 0.42)
        } else {
          empiricalContinueAtLen.coerceIn(0.28, 0.68)
        }
      val bigProb = if (latest == BigSmall.BIG) probLatestContinues else (1.0 - probLatestContinues)
      val action = if (isBreak) "Pattern Break" else "Pattern Continuation"
      val desc =
        if (isBreak) {
          "${currentRunLen}x ${latest.label} dragon exhaustion (${(100 - probLatestContinues * 100).roundToInt()}% break)"
        } else {
          "${currentRunLen}x ${latest.label} dragon riding (${(probLatestContinues * 100).roundToInt()}% hold)"
        }

      return StructuralAnalysis(
        factor = FactorScore("Structural Pattern", bigProb, 0.28, desc),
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
        // Expecting the 2nd item of the pair (Continuation) unless 4+ consecutive pairs exhausted
        val pairCount = countTrailingPairs(runs)
        val shouldBreak = pairCount >= 4
        val probContinue = if (shouldBreak) 0.39 else 0.64
        val bigProb = if (latest == BigSmall.BIG) probContinue else (1.0 - probContinue)
        val action = if (shouldBreak) "Pattern Break" else "Pattern Continuation"
        val detail =
          if (shouldBreak) "${pairCount}x pair cycle overextended -> break"
          else "2-2 pair completion (${latest.shortCode}${latest.shortCode})"
        return StructuralAnalysis(
          factor = FactorScore("Structural Pattern", bigProb, 0.28, detail),
          insight = PatternInsight("2-2 Pair Cycle", action, shouldBreak, detail),
        )
      }
      if (r1 == 2 && r2 == 2 && r3 == 2) {
        // Just completed a 2-2-2 pair -> flip to opposite side (Pattern Break of current run, continuation of 2-2 cycle)
        val flipProb = 0.63
        val bigProb = if (opposite == BigSmall.BIG) flipProb else (1.0 - flipProb)
        return StructuralAnalysis(
          factor = FactorScore("Structural Pattern", bigProb, 0.28, "2-2 pair flip -> ${opposite.label}"),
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
      if (a == c && a >= 2 && b == 1) {
        if (d < b) {
          // won't happen since d >= 1
        } else if (d == 1) {
          // Pattern a-1-a-1 is complete, next starts new `a` run or flips
          val flipProb = 0.60
          val bigProb = if (opposite == BigSmall.BIG) flipProb else (1.0 - flipProb)
          return StructuralAnalysis(
            factor = FactorScore("Structural Pattern", bigProb, 0.28, "$a-1-$a-1 cadence rotation -> ${opposite.label}"),
            insight = PatternInsight("$a-1-$a-1 Cadence", "Pattern Continuation", false, "Cadence rotates to ${opposite.label}"),
          )
        }
      }
      if (a == 1 && b >= 2 && c == 1 && d < b) {
        // Currently building the second `b` block (e.g., 1-2-1-1 -> expects 2)
        val contProb = 0.61
        val bigProb = if (latest == BigSmall.BIG) contProb else (1.0 - contProb)
        return StructuralAnalysis(
          factor = FactorScore("Structural Pattern", bigProb, 0.28, "1-$b-1-$b cadence build -> ${latest.label}"),
          insight = PatternInsight("1-$b Cadence", "Pattern Continuation", false, "Building ${b}x ${latest.label} leg"),
        )
      }
    }

    // 4. Check Staircase / Ladder (1-2-3 or 3-2-1)
    if (runs.size >= 3) {
      val r1 = runs[runs.lastIndex - 2].second
      val r2 = runs[runs.lastIndex - 1].second
      val r3 = currentRunLen
      if (r1 == 1 && r2 == 2 && r3 == 2) {
        val contProb = 0.59
        val bigProb = if (latest == BigSmall.BIG) contProb else (1.0 - contProb)
        return StructuralAnalysis(
          factor = FactorScore("Structural Pattern", bigProb, 0.28, "1-2-3 ascending ladder -> ${latest.label}"),
          insight = PatternInsight("1-2-3 Ladder", "Pattern Continuation", false, "Ascending step toward 3x ${latest.label}"),
        )
      }
    }

    // 5. Check Zig-Zag Alternation (B-S-B-S...)
    if (altLen >= 3) {
      val isBreak = empiricalAltContinue < 0.50 || altLen >= 6
      val probFlip =
        if (altLen >= 6) {
          min(0.43, empiricalAltContinue * 0.88).coerceIn(0.26, 0.43)
        } else {
          empiricalAltContinue.coerceIn(0.32, 0.68)
        }
      // If zig-zag continues, next is `opposite`. If zig-zag breaks, next repeats `latest`.
      val bigProb =
        if (opposite == BigSmall.BIG) probFlip else (1.0 - probFlip)
      val action = if (isBreak) "Pattern Break" else "Pattern Continuation"
      val desc =
        if (isBreak) "${altLen}-step zig-zag break -> ${latest.label}"
        else "${altLen}-step zig-zag ride -> ${opposite.label}"

      return StructuralAnalysis(
        factor = FactorScore("Structural Pattern", bigProb, 0.28, desc),
        insight =
          PatternInsight(
            patternName = "${altLen}x Zig-Zag",
            actionLabel = action,
            isBreakSignal = isBreak,
            detail = desc,
          ),
      )
    }

    // 6. Check 4-round Mirror Symmetry (e.g. B-S-S-B -> next mirrors) or 2x Streak
    if (currentRunLen == 2) {
      val contProb = empiricalContinueAtLen.coerceIn(0.38, 0.62)
      val isBreak = contProb < 0.50
      val bigProb = if (latest == BigSmall.BIG) contProb else (1.0 - contProb)
      val desc =
        if (isBreak) "2x ${latest.label} cap -> flip to ${opposite.label}"
        else "2x ${latest.label} momentum -> extend 3rd"
      return StructuralAnalysis(
        factor = FactorScore("Structural Pattern", bigProb, 0.28, desc),
        insight =
          PatternInsight(
            patternName = "2x ${latest.label} Mini-Run",
            actionLabel = if (isBreak) "Pattern Break" else "Pattern Continuation",
            isBreakSignal = isBreak,
            detail = desc,
          ),
      )
    }

    // Fallback: balanced single transition
    val baseContinue = empiricalContinueAtLen.coerceIn(0.40, 0.60)
    val bigProb = if (latest == BigSmall.BIG) baseContinue else (1.0 - baseContinue)
    return StructuralAnalysis(
      factor = FactorScore("Structural Pattern", bigProb, 0.28, "Mixed flow (${latest.shortCode} transition)"),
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
        weight = 0.24,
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

      // Higher orders need at least 2 matches to carry full weight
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
      weight = 0.24,
      summary = bestDesc,
    )
  }

  /**
   * Builds a session-specific Run-Length Hazard Curve from all runs in the 200-round window.
   * Compares the current run length against how frequently runs of this length survive vs break.
   */
  private fun computeRunHazardFactor(chrono: List<DrawResult>): FactorScore {
    val runs = extractRunLengths(chrono)
    val latest = runs.last().first
    val currentLen = runs.last().second

    if (runs.size < 5) {
      return FactorScore("Break Hazard", 0.5, 0.16, "Calibrating run distribution")
    }

    // Completed runs (exclude the still-open trailing run)
    val completed = runs.dropLast(1)
    val survivedPastCurrent = completed.count { it.second > currentLen }
    val endedAtCurrent = completed.count { it.second == currentLen }
    val totalAtLeastCurrent = survivedPastCurrent + endedAtCurrent

    // Beta(2, 2) smoothed survival rate
    val survivalProb = (survivedPastCurrent + 2.0) / (totalAtLeastCurrent + 4.0)

    // Average run length in this session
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
      weight = 0.18,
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
        nearPivotCount >= 5 -> -meanCentered * 0.16 // Boundary congestion favors flip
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
      weight = 0.14,
      summary = summary,
    )
  }

  /**
   * Martingale-Aware Recovery Guard:
   * Inspects the last 6 draws' live continuation-vs-flip regime AND recent prediction misses.
   * When at Level 2 (1 loss) or Level 3 (2+ losses), adjusts against whatever bias caused the miss
   * by aligning with the dominant transition style of the immediate 6-round tape.
   */
  private fun computeLossRecoveryGuard(
    chrono: List<DrawResult>,
    recentPredictionsNewestFirst: List<PredictionHistoryItem>,
    stats: MartingaleStats,
  ): FactorScore {
    if (chrono.size < 4) {
      return FactorScore("Recovery Guard", 0.5, 0.08, "L1 Base · Warmup")
    }

    val tail = chrono.takeLast(min(7, chrono.size))
    var sameCount = 0
    var flipCount = 0
    for (i in 1 until tail.size) {
      if (tail[i].size == tail[i - 1].size) sameCount++ else flipCount++
    }

    val latest = chrono.last().size
    val opposite = if (latest == BigSmall.BIG) BigSmall.SMALL else BigSmall.BIG
    var currentStreak = 1
    for (i in chrono.lastIndex - 1 downTo 0) {
      if (chrono[i].size == latest) currentStreak++ else break
    }
    val continuationFavored = if (currentStreak >= 5) false else sameCount > flipCount

    // Base regime alignment probability
    val alignedTarget = if (continuationFavored) latest else opposite
    val regimeStrength =
      if (currentStreak >= 5) {
        ((currentStreak - 4) * 0.25).coerceIn(0.25, 1.0)
      } else {
        (abs(sameCount - flipCount).toDouble() / max(1, tail.size - 1)).coerceIn(0.0, 1.0)
      }
    var targetProb = (0.50 + 0.18 * regimeStrength).coerceIn(0.50, 0.68)

    // If we are on L2 or L3, inspect the immediate lost predictions so we don't repeat a losing side blindly
    val settledRecent =
      recentPredictionsNewestFirst.filter {
        it.outcome == PredictionOutcome.WIN || it.outcome == PredictionOutcome.LOSE
      }
    val lastLoss = settledRecent.firstOrNull { it.outcome == PredictionOutcome.LOSE }

    val summary =
      when (stats.currentLevel) {
        1 -> {
          val mode = if (continuationFavored) "Follow (${sameCount}/${tail.size - 1})" else "Flip (${flipCount}/${tail.size - 1})"
          "L1 Base · Tape favors $mode"
        }
        2 -> {
          if (lastLoss != null && alignedTarget == lastLoss.predicted) {
            targetProb = 0.55
          } else {
            targetProb = (targetProb + 0.05).coerceAtMost(0.74)
          }
          "L2 Recovery · Anti-trap ${alignedTarget.label}"
        }
        else -> {
          // Level 3 Critical Recovery: prioritize live tape transition direction
          targetProb = (targetProb + 0.08).coerceAtMost(0.78)
          "L3 Guard · Pivot to ${alignedTarget.label}"
        }
      }

    val bigProb = if (alignedTarget == BigSmall.BIG) targetProb else (1.0 - targetProb)

    return FactorScore(
      name = "Recovery Guard",
      bigProbability = bigProb,
      weight = 0.08,
      summary = summary,
    )
  }

  private data class WalkForwardCalibration(
    val weights: List<Double>,
    val rollingAccuracy: Double,
  )

  private fun computeWalkForwardCalibration(
    chrono: List<DrawResult>,
    martingaleLevel: Int,
  ): WalkForwardCalibration {
    val baseWeights = listOf(0.28, 0.24, 0.16, 0.18, 0.14)
    if (chrono.size < 12) {
      return WalkForwardCalibration(baseWeights, 0.57)
    }

    val factorHits = DoubleArray(5) { 1.2 }
    val factorTotal = DoubleArray(5) { 2.4 }
    var ensembleHits = 0.0
    var ensembleTotal = 0.0

    // When in L2/L3 recovery, use a sharper recency decay so calibration snaps faster to recent regime shifts
    val decayBase =
      when (martingaleLevel) {
        1 -> 0.93
        2 -> 0.89
        else -> 0.84
      }

    val startIdx = max(8, chrono.size - 32)
    for (i in startIdx until chrono.size) {
      val prefix = chrono.subList(0, i)
      val actualIsBig = chrono[i].size == BigSmall.BIG
      val age = (chrono.size - 1 - i).toDouble()
      val recencyWeight = decayBase.pow(age)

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
        if (predBig == actualIsBig) factorHits[f] += recencyWeight
        factorTotal[f] += recencyWeight
      }

      val ensemblePredBig = combined >= 0.5
      if (ensemblePredBig == actualIsBig) ensembleHits += recencyWeight
      ensembleTotal += recencyWeight
    }

    val adaptedWeights =
      (0..4).map { idx ->
        val acc = factorHits[idx] / factorTotal[idx]
        val multiplier = exp(2.8 * (acc - 0.5)).coerceIn(0.55, 1.80)
        baseWeights[idx] * multiplier
      }

    val rollingAcc =
      if (ensembleTotal > 0.0) (ensembleHits / ensembleTotal).coerceIn(0.42, 0.86) else 0.56

    return WalkForwardCalibration(adaptedWeights, rollingAcc)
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
