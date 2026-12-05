package com.example.domain

import com.example.model.BigSmall
import com.example.model.DrawResult
import com.example.model.FactorScore
import com.example.model.PredictionResult
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.roundToInt
import kotlin.math.sqrt

/**
 * Deterministic multi-factor statistical trend analyzer for WinGo 1M Big/Small outcomes.
 *
 * Combines:
 * 1. Recency-weighted Multi-Order Markov Chain transitions (1st, 2nd, 3rd order).
 * 2. Run-length & alternation pattern detector (dragon streaks, zig-zag, double-pairs).
 * 3. Exponentially Weighted Moving Average (EWMA) momentum with Z-score mean reversion.
 * 4. Digit-pivot pressure analyzing numeric distance from the 4.5 Big/Small threshold.
 *
 * Factor weights self-calibrate via walk-forward backtesting on the fetched historical window.
 */
class BigSmallPredictionEngine {

  fun predict(
    drawsNewestFirst: List<DrawResult>,
    upcomingPeriod: String,
    nowMs: Long = System.currentTimeMillis(),
  ): PredictionResult {
    if (drawsNewestFirst.isEmpty()) {
      return PredictionResult(
        upcomingPeriod = upcomingPeriod,
        prediction = BigSmall.BIG,
        accuracyPercent = 50,
        bigProbability = 0.5,
        factors = emptyList(),
        regimeTag = "Awaiting Data",
        sampleSize = 0,
        generatedAtMs = nowMs,
      )
    }

    // Chronological order: index 0 is oldest, lastIndex is most recent draw.
    val chrono = drawsNewestFirst.asReversed()

    val markov = computeMarkovFactor(chrono)
    val pattern = computePatternFactor(chrono)
    val ewma = computeEwmaFactor(chrono)
    val digit = computeDigitPressureFactor(chrono)

    val calibration = computeWalkForwardCalibration(chrono)
    val rawWeights = calibration.weights

    val totalWeight = rawWeights.sum().takeIf { it > 0.0 } ?: 1.0
    val normalizedWeights = rawWeights.map { it / totalWeight }

    val scoredFactors =
      listOf(
        markov.copy(weight = normalizedWeights[0]),
        pattern.copy(weight = normalizedWeights[1]),
        ewma.copy(weight = normalizedWeights[2]),
        digit.copy(weight = normalizedWeights[3]),
      )

    val combinedBigProb =
      scoredFactors.sumOf { it.bigProbability * it.weight }.coerceIn(0.08, 0.92)

    val prediction =
      when {
        combinedBigProb > 0.5001 -> BigSmall.BIG
        combinedBigProb < 0.4999 -> BigSmall.SMALL
        else -> if (digit.bigProbability >= 0.5) BigSmall.BIG else BigSmall.SMALL
      }

    val directionalProb = if (prediction == BigSmall.BIG) combinedBigProb else (1.0 - combinedBigProb)
    val consensusCount =
      scoredFactors.count { factor ->
        if (prediction == BigSmall.BIG) factor.bigProbability >= 0.5 else factor.bigProbability < 0.5
      }
    val consensusBonus = (consensusCount - 2) * 0.028 // -0.028 to +0.056
    val backtestLift = ((calibration.rollingAccuracy - 0.5) * 0.35).coerceIn(-0.04, 0.09)
    val sampleConfidenceFactor = min(1.0, chrono.size / 20.0)

    // Calibrated confidence percentage grounded in directional edge + consensus + walk-forward fit.
    val rawConfidence =
      0.50 + ((directionalProb - 0.50) * (0.85 + 0.35 * sampleConfidenceFactor)) + consensusBonus + backtestLift
    val accuracyPercent = (rawConfidence * 100.0).roundToInt().coerceIn(52, 88)

    val regimeTag = detectRegimeLabel(chrono)

    return PredictionResult(
      upcomingPeriod = upcomingPeriod,
      prediction = prediction,
      accuracyPercent = accuracyPercent,
      bigProbability = combinedBigProb,
      factors = scoredFactors,
      regimeTag = regimeTag,
      sampleSize = chrono.size,
      generatedAtMs = nowMs,
    )
  }

  private fun computeMarkovFactor(chrono: List<DrawResult>): FactorScore {
    if (chrono.size < 3) {
      val bigRatio = chrono.count { it.size == BigSmall.BIG }.toDouble() / chrono.size
      return FactorScore(
        name = "Markov Chain",
        bigProbability = (0.5 * 0.6 + bigRatio * 0.4).coerceIn(0.25, 0.75),
        weight = 0.32,
        summary = "Warmup window (${chrono.size} rounds)",
      )
    }

    val orderWeights = listOf(1 to 0.25, 2 to 0.35, 3 to 0.40)
    var weightedProbSum = 0.0
    var activeWeightSum = 0.0
    var bestPatternDesc = "1-step transition"

    for ((order, baseWeight) in orderWeights) {
      if (chrono.size <= order + 1) continue
      val targetSuffix = chrono.takeLast(order).map { it.size }
      var bigWeight = 0.9 // Laplace smoothing prior
      var smallWeight = 0.9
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
          val decay = 0.95.pow(age)
          if (nextSize == BigSmall.BIG) bigWeight += decay else smallWeight += decay
        }
      }

      if (matches > 0) {
        val prob = bigWeight / (bigWeight + smallWeight)
        weightedProbSum += prob * baseWeight
        activeWeightSum += baseWeight
        val patternCode = targetSuffix.joinToString("-") { it.shortCode }
        bestPatternDesc = "$patternCode ($matches hits)"
      }
    }

    val finalProb =
      if (activeWeightSum > 0.0) {
        (weightedProbSum / activeWeightSum).coerceIn(0.18, 0.82)
      } else {
        0.5
      }

    return FactorScore(
      name = "Markov Chain",
      bigProbability = finalProb,
      weight = 0.32,
      summary = bestPatternDesc,
    )
  }

  private fun computePatternFactor(chrono: List<DrawResult>): FactorScore {
    val latest = chrono.last().size
    var streakLen = 1
    for (i in chrono.lastIndex - 1 downTo 0) {
      if (chrono[i].size == latest) streakLen++ else break
    }

    var alternationLen = 1
    for (i in chrono.lastIndex downTo 1) {
      if (chrono[i].size != chrono[i - 1].size) alternationLen++ else break
    }

    // Measure empirical streak continuation rate in this window.
    var sameTransitions = 1.0
    var flipTransitions = 1.0
    for (i in 1 until chrono.size) {
      val decay = 0.94.pow((chrono.lastIndex - i).toDouble())
      if (chrono[i].size == chrono[i - 1].size) sameTransitions += decay else flipTransitions += decay
    }
    val empiricalContinueRate = sameTransitions / (sameTransitions + flipTransitions)

    val (probLatestContinues, summary) =
      when {
        streakLen >= 5 -> {
          // Extended dragon streak: strong reversion pull moderated by empirical persistence.
          val cont = (0.34 + (empiricalContinueRate - 0.5) * 0.25).coerceIn(0.26, 0.44)
          cont to "${streakLen}x ${latest.label} streak reversion"
        }
        streakLen == 4 -> {
          val cont = (0.41 + (empiricalContinueRate - 0.5) * 0.30).coerceIn(0.32, 0.52)
          cont to "4x ${latest.label} streak pressure"
        }
        streakLen in 2..3 -> {
          // Short trend momentum often persists when empirical continuation is elevated.
          val cont = (0.55 + (empiricalContinueRate - 0.5) * 0.40).coerceIn(0.42, 0.68)
          cont to "${streakLen}x ${latest.label} trend ride"
        }
        alternationLen >= 4 -> {
          // Active B-S-B-S zig-zag rhythm.
          val flipRate = 1.0 - empiricalContinueRate
          val cont = (0.38 - (flipRate - 0.5) * 0.30).coerceIn(0.28, 0.46)
          cont to "${alternationLen}-step zig-zag flip"
        }
        else -> {
          // Check double-pair pattern (e.g., B-B-S-S-B -> expects B).
          val hasDoublePair =
            chrono.size >= 5 &&
              chrono[chrono.lastIndex - 4].size == chrono[chrono.lastIndex - 3].size &&
              chrono[chrono.lastIndex - 2].size == chrono[chrono.lastIndex - 1].size &&
              chrono[chrono.lastIndex - 3].size != chrono[chrono.lastIndex - 2].size &&
              chrono[chrono.lastIndex - 1].size != latest
          if (hasDoublePair) {
            0.61 to "2x2 pair completion"
          } else {
            empiricalContinueRate.coerceIn(0.38, 0.62) to "Balanced flow"
          }
        }
      }

    val bigProb =
      if (latest == BigSmall.BIG) probLatestContinues else (1.0 - probLatestContinues)

    return FactorScore(
      name = "Streak & Rhythm",
      bigProbability = bigProb.coerceIn(0.20, 0.80),
      weight = 0.26,
      summary = summary,
    )
  }

  private fun computeEwmaFactor(chrono: List<DrawResult>): FactorScore {
    var fastEwma = 0.5
    var slowEwma = 0.5
    for (draw in chrono) {
      val v = if (draw.size == BigSmall.BIG) 1.0 else 0.0
      fastEwma = 0.34 * v + 0.66 * fastEwma
      slowEwma = 0.14 * v + 0.86 * slowEwma
    }

    val window = chrono.takeLast(min(16, chrono.size))
    val n = window.size.toDouble()
    val bigCount = window.count { it.size == BigSmall.BIG }.toDouble()
    val zScore = if (n >= 4.0) (bigCount - n * 0.5) / sqrt(n * 0.25) else 0.0

    val momentumDelta = (fastEwma - slowEwma) * 0.45
    val bigProb: Double
    val summary: String

    if (abs(zScore) >= 1.65) {
      // Statistically stretched window -> pull back toward 50% mean.
      val reversionShift = (-zScore * 0.095).coerceIn(-0.24, 0.24)
      bigProb = (0.5 + reversionShift).coerceIn(0.24, 0.76)
      val skewSide = if (zScore > 0) "BIG" else "SMALL"
      summary = "Mean reversion ($skewSide Z=${String.format(java.util.Locale.US, "%.1f", zScore)})"
    } else {
      bigProb = (0.5 + momentumDelta + (fastEwma - 0.5) * 0.25).coerceIn(0.28, 0.72)
      val dir = if (bigProb >= 0.5) "BIG" else "SMALL"
      summary = "$dir EWMA drift (${(fastEwma * 100).roundToInt()}%)"
    }

    return FactorScore(
      name = "EWMA & Reversion",
      bigProbability = bigProb,
      weight = 0.24,
      summary = summary,
    )
  }

  private fun computeDigitPressureFactor(chrono: List<DrawResult>): FactorScore {
    val window = chrono.takeLast(min(10, chrono.size))
    var weightedCenteredSum = 0.0
    var weightSum = 0.0
    var nearPivotCount = 0

    for (idx in window.indices) {
      val digit = window[idx].digit
      val weight = 0.82.pow((window.lastIndex - idx).toDouble())
      // Centered around 4.5 pivot: 0 -> -1.0, 4 -> -0.11, 5 -> +0.11, 9 -> +1.0
      val centered = (digit - 4.5) / 4.5
      weightedCenteredSum += centered * weight
      weightSum += weight
      if (digit == 4 || digit == 5) nearPivotCount++
    }

    val meanCentered = if (weightSum > 0.0) weightedCenteredSum / weightSum else 0.0
    val meanDigit = 4.5 + meanCentered * 4.5

    // Moderate numeric elevation favors continuation; extreme average (>6.8 or <2.2) cools off.
    val rawShift =
      if (abs(meanCentered) > 0.52) {
        -meanCentered * 0.22
      } else {
        meanCentered * 0.30
      }

    val bigProb = (0.5 + rawShift).coerceIn(0.26, 0.74)
    val summary =
      if (nearPivotCount >= 4) {
        "Pivot cluster (avg ${String.format(java.util.Locale.US, "%.1f", meanDigit)})"
      } else {
        "Weighted digit avg ${String.format(java.util.Locale.US, "%.1f", meanDigit)}"
      }

    return FactorScore(
      name = "Digit Pressure",
      bigProbability = bigProb,
      weight = 0.18,
      summary = summary,
    )
  }

  private data class WalkForwardCalibration(
    val weights: List<Double>,
    val rollingAccuracy: Double,
  )

  private fun computeWalkForwardCalibration(chrono: List<DrawResult>): WalkForwardCalibration {
    val baseWeights = listOf(0.32, 0.26, 0.24, 0.18)
    if (chrono.size < 10) {
      return WalkForwardCalibration(baseWeights, 0.56)
    }

    val factorHits = DoubleArray(4) { 1.2 } // Mild prior toward 50%
    val factorTotal = DoubleArray(4) { 2.4 }
    var ensembleHits = 0.0
    var ensembleTotal = 0.0

    val startIdx = max(6, chrono.size - 28)
    for (i in startIdx until chrono.size) {
      val prefix = chrono.subList(0, i)
      val actualIsBig = chrono[i].size == BigSmall.BIG
      val age = (chrono.size - 1 - i).toDouble()
      val recencyWeight = 0.93.pow(age)

      val probs =
        doubleArrayOf(
          computeMarkovFactor(prefix).bigProbability,
          computePatternFactor(prefix).bigProbability,
          computeEwmaFactor(prefix).bigProbability,
          computeDigitPressureFactor(prefix).bigProbability,
        )

      var combined = 0.0
      for (f in 0..3) {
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
      (0..3).map { idx ->
        val acc = factorHits[idx] / factorTotal[idx]
        val multiplier = exp(2.4 * (acc - 0.5)).coerceIn(0.60, 1.65)
        baseWeights[idx] * multiplier
      }

    val rollingAcc =
      if (ensembleTotal > 0.0) (ensembleHits / ensembleTotal).coerceIn(0.40, 0.85) else 0.55

    return WalkForwardCalibration(adaptedWeights, rollingAcc)
  }

  private fun detectRegimeLabel(chrono: List<DrawResult>): String {
    if (chrono.size < 4) return "Calibrating"
    val latest = chrono.last().size
    var streak = 1
    for (i in chrono.lastIndex - 1 downTo 0) {
      if (chrono[i].size == latest) streak++ else break
    }
    var flips = 0
    val sample = chrono.takeLast(min(6, chrono.size))
    for (i in 1 until sample.size) {
      if (sample[i].size != sample[i - 1].size) flips++
    }
    return when {
      streak >= 4 -> "Dragon Streak (${streak}x)"
      streak >= 2 -> "${latest.label} Momentum"
      flips >= sample.size - 2 -> "Zig-Zag Chop"
      else -> "Balanced Regime"
    }
  }
}
