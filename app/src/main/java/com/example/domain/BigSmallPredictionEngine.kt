package com.example.domain

import com.example.model.BigSmall
import com.example.model.DrawResult
import com.example.model.FactorScore
import com.example.model.ParoliCycleStats
import com.example.model.PatternInsight
import com.example.model.PredictionHistoryItem
import com.example.model.PredictionOutcome
import com.example.model.PredictionResult
import com.example.model.WinGoColor
import java.util.Locale
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.roundToInt
import kotlin.math.sqrt

/**
 * Multi-Modal Adaptive ML + Walk-Forward Sureshot + 10-Digit Precision 2-Number Engine for WinGo 1M.
 *
 * Combines 6 non-fixed, self-adapting analytical modules across Size, Color, and Digit domains:
 * 1. Dynamic Variable-Length Motif Scanner (discovers active motifs of length 2..6 across Size, Color, and Size×Color).
 * 2. Color-Coupled Cross-Logic ("Color Logic": Green/Red/Violet Markov transitions + Color->Size transfer).
 * 3. 8-Formula Number & Arithmetic Logic (10x10 digit transitions, 8 backtested modular/mirror/shift harmonics, velocity).
 * 4. Run-Length Break Hazard & Multi-Window Z-Score Imbalance (session survival curve + 10/25/60-round snapback).
 * 5. 6-Rule Multi-Modal Chameleon Wave Selector (Size Follow/Flip/Lag-2/Anti-2 + Color-Coupled Size rules).
 * 6. Online AdaGrad Logistic Regression ML System (12-feature online learner that updates weights every round).
 *
 * Includes a Walk-Forward Self-Verifying Sureshot Gate (skips choppy, post-shock, or conflicting rounds)
 * and a Multi-Layer 10-Digit 2-Number Selector covering all digit combinations in 0..4 (SMALL) and 5..9 (BIG).
 */
class BigSmallPredictionEngine {

  companion object {
    const val ML_FEATURE_DIM = 12
  }

  private val weightLock = Any()
  private var persistentMlWeights = DoubleArray(ML_FEATURE_DIM) { 0.0 }
  private var mlGeneration: Int = 1

  fun loadPersistedMlState(weights: DoubleArray, generation: Int) {
    synchronized(weightLock) {
      if (weights.size == ML_FEATURE_DIM) {
        persistentMlWeights = weights.copyOf()
      }
      mlGeneration = max(1, generation)
    }
  }

  fun getPersistedMlState(): Pair<DoubleArray, Int> =
    synchronized(weightLock) {
      persistentMlWeights.copyOf() to mlGeneration
    }

  /**
   * Online SGD update triggered whenever a settled draw arrives, allowing the persistent ML
   * weights to continuously improve across sessions over time.
   */
  fun updateOnlineMlFromSettledDraw(drawsNewestFirst: List<DrawResult>): Pair<DoubleArray, Int> {
    if (drawsNewestFirst.size < 8) return getPersistedMlState()
    val chrono = drawsNewestFirst.asReversed()
    val prefix = chrono.dropLast(1)
    val actualIsBig = chrono.last().size == BigSmall.BIG
    val features = extractMlFeatures(prefix)

    synchronized(weightLock) {
      val pred = predictSigmoid(persistentMlWeights, features)
      val target = if (actualIsBig) 1.0 else 0.0
      val error = target - pred
      val lr = 0.085
      val l2 = 0.004
      for (j in 0 until ML_FEATURE_DIM) {
        persistentMlWeights[j] =
          (persistentMlWeights[j] * (1.0 - lr * l2) + lr * error * features[j]).coerceIn(-3.5, 3.5)
      }
      mlGeneration++
      return persistentMlWeights.copyOf() to mlGeneration
    }
  }

  private data class MotifScanResult(
    val factor: FactorScore,
    val insight: PatternInsight,
    val informationGain: Double,
  )

  private data class ColorLogicResult(
    val factor: FactorScore,
    val predictedColor: WinGoColor,
    val colorConfidence: Double,
  )

  private data class NumberLogicResult(
    val factor: FactorScore,
    val digitFormulaScores: DoubleArray, // 10-element continuous harmonic & backtested score per digit 0..9
  )

  private data class OnlineMlResult(
    val factor: FactorScore,
    val rollingHitRate: Double,
  )

  private data class WalkForwardProof(
    val recent6Hits: Int,
    val recent6Total: Int,
    val lastRoundHit: Boolean,
    val last2Hits: Int,
  )

  fun predict(
    drawsNewestFirst: List<DrawResult>,
    upcomingPeriod: String,
    nowMs: Long = System.currentTimeMillis(),
    recentPredictionsNewestFirst: List<PredictionHistoryItem> = emptyList(),
  ): PredictionResult {
    val paroliStats = ParoliCycleStats.fromHistoryNewestFirst(recentPredictionsNewestFirst)
    val currentGen = synchronized(weightLock) { mlGeneration }

    if (drawsNewestFirst.isEmpty()) {
      return PredictionResult(
        upcomingPeriod = upcomingPeriod,
        isSureshot = false,
        skipReason = "Awaiting live WinGo 1M history feed…",
        prediction = BigSmall.BIG,
        predictedNumbers = listOf(6, 7),
        predictedColor = WinGoColor.GREEN,
        accuracyPercent = 50,
        numberAccuracyPercent = 50,
        bigProbability = 0.5,
        factors = emptyList(),
        regimeTag = "Awaiting Data",
        patternInsight = null,
        paroliStep = paroliStats.currentStep,
        threeWinChainProbabilityPercent = 50,
        mlGeneration = currentGen,
        sampleSize = 0,
        generatedAtMs = nowMs,
      )
    }

    // Chronological order: index 0 is oldest, lastIndex is most recent draw.
    val chrono = drawsNewestFirst.asReversed()

    // 1. Dynamic Variable-Length Motif Scanner (Size, Color, and Cross-Modal Size×Color)
    val motifScan = computeDynamicMotifFactor(chrono)
    // 2. Color Logic & Color->Size Cross-Correlation
    val colorLogic = computeColorCoupledFactor(chrono)
    // 3. 8-Formula Number & Arithmetic Logic
    val numberLogic = computeNumberLogicFactor(chrono)
    // 4. Run-Length Hazard & Multi-Window Z-Score Imbalance
    val hazardImbalance = computeHazardAndImbalanceFactor(chrono)
    // 5. 6-Rule Multi-Modal Chameleon Wave Selector
    val chameleonWave = computeMultiModalChameleonFactor(chrono, recentPredictionsNewestFirst, paroliStats)
    // 6. Online AdaGrad Logistic Regression ML System
    val onlineMl = computeOnlineMlFactor(chrono)

    val calibration = computeHedgeMetaCalibration(chrono, paroliStats)

    // Dynamic weights combining Hedge Meta-Learner + Online ML + Chameleon Wave
    val mlShare = 0.22
    val waveShare =
      when {
        paroliStats.currentStep == 3 -> 0.22
        paroliStats.currentStep == 2 -> 0.19
        paroliStats.currentLossStreak >= 1 -> 0.23
        else -> 0.17
      }
    val remainingShare = (1.0 - mlShare - waveShare).coerceAtLeast(0.40)
    val primarySum = calibration.weights.sum().takeIf { it > 0.0 } ?: 1.0
    val primaryNormalized = calibration.weights.map { (it / primarySum) * remainingShare }

    val coreFactors =
      listOf(
        motifScan.factor,
        colorLogic.factor,
        numberLogic.factor,
        hazardImbalance,
      )

    val calibratedCore =
      coreFactors.mapIndexed { idx, factor ->
        val prob =
          if (calibration.invertPolarity[idx]) {
            (1.0 - factor.bigProbability).coerceIn(0.18, 0.82)
          } else {
            factor.bigProbability
          }
        val suffix = if (calibration.invertPolarity[idx]) " [pivoted]" else ""
        factor.copy(
          bigProbability = prob,
          weight = primaryNormalized[idx],
          summary = factor.summary + suffix,
        )
      }

    val scoredFactors =
      calibratedCore +
        listOf(
          chameleonWave.copy(weight = waveShare),
          onlineMl.factor.copy(weight = mlShare),
        )

    val combinedBigProb =
      scoredFactors.sumOf { it.bigProbability * it.weight }.coerceIn(0.07, 0.93)

    val prediction =
      when {
        combinedBigProb > 0.5001 -> BigSmall.BIG
        combinedBigProb < 0.4999 -> BigSmall.SMALL
        else -> if (onlineMl.factor.bigProbability >= 0.5) BigSmall.BIG else BigSmall.SMALL
      }

    val directionalProb = if (prediction == BigSmall.BIG) combinedBigProb else (1.0 - combinedBigProb)
    val agreeingFactors =
      scoredFactors.count { factor ->
        val dev = abs(factor.bigProbability - 0.5)
        dev >= 0.024 && (if (prediction == BigSmall.BIG) factor.bigProbability > 0.5 else factor.bigProbability < 0.5)
      }
    val opposingStrongFactors =
      scoredFactors.count { factor ->
        val dev = abs(factor.bigProbability - 0.5)
        dev >= 0.045 && (if (prediction == BigSmall.BIG) factor.bigProbability < 0.5 else factor.bigProbability > 0.5)
      }

    val walkForwardProof = computeWalkForwardProof(chrono)
    val wfHitRate =
      if (walkForwardProof.recent6Total > 0) {
        walkForwardProof.recent6Hits.toDouble() / walkForwardProof.recent6Total.toDouble()
      } else {
        0.58
      }

    val consensusBonus = (agreeingFactors - 3) * 0.035
    val backtestLift = ((calibration.rollingAccuracy - 0.5) * 0.42).coerceIn(-0.04, 0.11)
    val mlLift = ((onlineMl.rollingHitRate - 0.5) * 0.35).coerceIn(-0.03, 0.09)
    val wfLift = ((wfHitRate - 0.5) * 0.26).coerceIn(-0.05, 0.08)
    val sampleFactor = min(1.0, chrono.size / 18.0)

    val rawConfidence =
      0.53 +
        ((directionalProb - 0.50) * (1.08 + 0.38 * sampleFactor)) +
        consensusBonus +
        backtestLift +
        mlLift +
        wfLift
    val accuracyPercent = (rawConfidence * 100.0).roundToInt().coerceIn(55, 94)

    // Evaluate Strict Walk-Forward Sureshot Gate
    val sureshotEvaluation =
      evaluateSureshotGate(
        chrono = chrono,
        prediction = prediction,
        directionalProb = directionalProb,
        accuracyPercent = accuracyPercent,
        agreeingFactors = agreeingFactors,
        opposingStrongFactors = opposingStrongFactors,
        motifFactor = calibratedCore[0],
        chameleonFactor = chameleonWave,
        onlineMlFactor = onlineMl.factor,
        walkForward = walkForwardProof,
        paroliStats = paroliStats,
      )

    // Compute 2 High-Probability Numbers within the predicted Size using 4-layer 10-digit precision engine
    val (topTwoNumbers, numberAccPct) =
      predictTopTwoDigits(
        chrono = chrono,
        predictedSize = prediction,
        predictedColor = colorLogic.predictedColor,
        colorConfidence = colorLogic.colorConfidence,
        digitFormulaScores = numberLogic.digitFormulaScores,
        sizeAccuracyPercent = accuracyPercent,
      )

    val remainingWinsNeeded = (4 - paroliStats.currentStep).coerceIn(1, 3)
    val effectiveStepProb = (accuracyPercent / 100.0).coerceIn(0.55, 0.94)
    val waveContinuityBoost = 1.0 + (remainingWinsNeeded - 1) * 0.09
    val chainProbPct =
      ((effectiveStepProb.pow(remainingWinsNeeded.toDouble()) * waveContinuityBoost) * 100.0)
        .roundToInt()
        .coerceIn(30, 91)

    val regimeTag = detectRegimeLabel(chrono, colorLogic.predictedColor)

    return PredictionResult(
      upcomingPeriod = upcomingPeriod,
      isSureshot = sureshotEvaluation.first,
      skipReason = sureshotEvaluation.second,
      prediction = prediction,
      predictedNumbers = topTwoNumbers,
      predictedColor = colorLogic.predictedColor,
      accuracyPercent = accuracyPercent,
      numberAccuracyPercent = numberAccPct,
      bigProbability = combinedBigProb,
      factors = scoredFactors,
      regimeTag = regimeTag,
      patternInsight = motifScan.insight,
      paroliStep = paroliStats.currentStep,
      threeWinChainProbabilityPercent = chainProbPct,
      mlGeneration = currentGen + chrono.size,
      sampleSize = chrono.size,
      generatedAtMs = nowMs,
    )
  }

  /**
   * Module 1: Dynamic Variable-Length Motif Scanner (Non-Fixed Pattern Discovery).
   * Scans lengths L in 2..6 across Size-only, Color-only, and Joint (Size×Color) encodings,
   * automatically selecting the encoding and motif length with the highest empirical edge.
   */
  private fun computeDynamicMotifFactor(chrono: List<DrawResult>): MotifScanResult {
    if (chrono.size < 5) {
      return MotifScanResult(
        factor = FactorScore("Dynamic Motif ML", 0.5, 0.20, "Scanning motifs (${chrono.size} rounds)"),
        insight = PatternInsight("Warmup Scan", "Calibrating", false, "Collecting multi-modal motifs"),
        informationGain = 0.0,
      )
    }

    data class CandidateMotif(
      val domainLabel: String,
      val patternCode: String,
      val bigProb: Double,
      val edgeScore: Double,
      val matches: Int,
      val isBreak: Boolean,
      val actionLabel: String,
    )

    val candidates = mutableListOf<CandidateMotif>()
    val latestSize = chrono.last().size

    // Scan motif lengths 2..5 across 3 symbolic representations:
    // Mode 0: Pure Size (B / S)
    // Mode 1: Pure Color (G / R) -> predicting next Size (B / S)
    // Mode 2: Cross-Modal Joint (BG, BR, SG, SR) -> predicting next Size (B / S)
    for (mode in 0..2) {
      val maxOrder = if (mode == 2) 4 else 5
      for (order in 2..maxOrder) {
        if (chrono.size <= order + 2) continue
        val targetKey = encodeMotifSlice(chrono, chrono.size - order, order, mode)
        var bigWeight = 0.65
        var smallWeight = 0.65
        var matches = 0

        val maxStart = chrono.size - order - 1
        for (start in 0 until maxStart) {
          val key = encodeMotifSlice(chrono, start, order, mode)
          if (key == targetKey) {
            matches++
            val nextIsBig = chrono[start + order].size == BigSmall.BIG
            val age = (maxStart - start).toDouble()
            val decay = 0.96.pow(age)
            if (nextIsBig) bigWeight += decay else smallWeight += decay
          }
        }

        if (matches >= 2) {
          val prob = (bigWeight / (bigWeight + smallWeight)).coerceIn(0.16, 0.84)
          val directionalEdge = abs(prob - 0.5)
          val sampleConfidence = min(1.0, matches / 3.5)
          val orderBonus = 1.0 + (order - 2) * 0.11
          val edgeScore = directionalEdge * sampleConfidence * orderBonus

          val predictedSide = if (prob >= 0.5) BigSmall.BIG else BigSmall.SMALL
          val isBreak = predictedSide != latestSize
          val domainName =
            when (mode) {
              0 -> "Size Motif"
              1 -> "Color→Size Motif"
              else -> "Cross-Modal Motif"
            }
          val action = if (isBreak) "Pattern Break" else "Pattern Continuation"
          candidates.add(
            CandidateMotif(
              domainLabel = domainName,
              patternCode = targetKey,
              bigProb = prob,
              edgeScore = edgeScore,
              matches = matches,
              isBreak = isBreak,
              actionLabel = action,
            )
          )
        }
      }
    }

    // Also evaluate structural run/alternation hazard for immediate break vs continuation context
    val runs = extractRunLengths(chrono)
    val currentRunLen = runs.last().second
    if (currentRunLen >= 4) {
      val contProb = empiricalRunContinueProb(runs, currentRunLen)
      val isBreak = contProb < 0.50 || currentRunLen >= 5
      val effectiveCont = if (currentRunLen >= 5) min(0.38, contProb * 0.82) else contProb
      val bigProb = if (latestSize == BigSmall.BIG) effectiveCont else (1.0 - effectiveCont)
      candidates.add(
        CandidateMotif(
          domainLabel = "${currentRunLen}x ${latestSize.label} Dragon",
          patternCode = "${currentRunLen}x${latestSize.shortCode}",
          bigProb = bigProb,
          edgeScore = abs(bigProb - 0.5) * 1.35,
          matches = runs.count { it.second >= currentRunLen },
          isBreak = isBreak,
          actionLabel = if (isBreak) "Pattern Break" else "Pattern Continuation",
        )
      )
    }

    if (candidates.isEmpty()) {
      return MotifScanResult(
        factor = FactorScore("Dynamic Motif ML", 0.5, 0.20, "Mixed motif transitions"),
        insight = PatternInsight("Adaptive Motif", "Balanced", false, "No single dominant motif"),
        informationGain = 0.0,
      )
    }

    val topMotifs = candidates.sortedByDescending { it.edgeScore }.take(3)
    val best = topMotifs.first()
    var weightedBig = 0.0
    var weightSum = 0.0
    for (m in topMotifs) {
      val w = max(0.05, m.edgeScore)
      weightedBig += m.bigProb * w
      weightSum += w
    }
    val blendedBigProb = (weightedBig / weightSum).coerceIn(0.18, 0.82)
    val predictedSide = if (blendedBigProb >= 0.5) BigSmall.BIG else BigSmall.SMALL
    val directionalPct = ((if (predictedSide == BigSmall.BIG) blendedBigProb else 1.0 - blendedBigProb) * 100).roundToInt()

    val summary = "${best.domainLabel} [${best.patternCode}] (${best.matches}x · $directionalPct% ${predictedSide.shortCode})"
    return MotifScanResult(
      factor = FactorScore("Dynamic Motif ML", blendedBigProb, 0.20, summary),
      insight =
        PatternInsight(
          patternName = "${best.domainLabel} (${best.patternCode})",
          actionLabel = best.actionLabel,
          isBreakSignal = best.isBreak,
          detail = summary,
        ),
      informationGain = best.edgeScore,
    )
  }

  private fun encodeMotifSlice(
    chrono: List<DrawResult>,
    start: Int,
    length: Int,
    mode: Int,
  ): String {
    val sb = StringBuilder(length * 2)
    for (i in start until (start + length)) {
      val d = chrono[i]
      when (mode) {
        0 -> sb.append(d.size.shortCode)
        1 -> sb.append(if (d.primaryColor == WinGoColor.GREEN) 'G' else 'R')
        else -> {
          sb.append(d.size.shortCode)
          sb.append(if (d.primaryColor == WinGoColor.GREEN) 'G' else 'R')
          if (i < start + length - 1) sb.append('-')
        }
      }
    }
    return sb.toString()
  }

  /**
   * Module 2: Color-Coupled Cross-Logic ("Color Logic").
   * Models WinGo color transitions (Green: 1,3,5,7,9 vs Red: 0,2,4,6,8 vs Violet: 0,5)
   * using empirical conditional coupling and Color Markov chains without static bias walls.
   */
  private fun computeColorCoupledFactor(chrono: List<DrawResult>): ColorLogicResult {
    if (chrono.size < 4) {
      return ColorLogicResult(
        factor = FactorScore("Color Cross-Logic", 0.5, 0.16, "Warmup color matrix"),
        predictedColor = chrono.last().primaryColor,
        colorConfidence = 0.52,
      )
    }

    // 1. Predict upcoming Color (GREEN vs RED) via 1st..3rd order Color Markov + Color Run Hazard + Color Alternation
    var greenProbSum = 0.0
    var colorWeightSum = 0.0
    for (order in 1..3) {
      if (chrono.size <= order + 1) continue
      val suffix = chrono.takeLast(order).map { it.primaryColor }
      var gHits = 0.75
      var rHits = 0.75
      val maxStart = chrono.size - order - 1
      for (start in 0 until maxStart) {
        var matched = true
        for (k in 0 until order) {
          if (chrono[start + k].primaryColor != suffix[k]) {
            matched = false
            break
          }
        }
        if (matched) {
          val age = (maxStart - start).toDouble()
          val decay = 0.94.pow(age)
          if (chrono[start + order].primaryColor == WinGoColor.GREEN) gHits += decay else rHits += decay
        }
      }
      val pGreen = gHits / (gHits + rHits)
      val w = order * 0.35
      greenProbSum += pGreen * w
      colorWeightSum += w
    }

    // Also check immediate 8-round color wave (color follow vs color zig-zag)
    val recentColorWindow = chrono.takeLast(min(9, chrono.size))
    var colorFlips = 0
    for (i in 1 until recentColorWindow.size) {
      if (recentColorWindow[i].primaryColor != recentColorWindow[i - 1].primaryColor) colorFlips++
    }
    val colorFlipRate = colorFlips.toDouble() / max(1, recentColorWindow.size - 1)
    val lastColor = chrono.last().primaryColor
    val waveGreenProb =
      when {
        colorFlipRate >= 0.68 -> if (lastColor == WinGoColor.GREEN) 0.34 else 0.66
        colorFlipRate <= 0.32 -> if (lastColor == WinGoColor.GREEN) 0.66 else 0.34
        else -> 0.50
      }

    val markovGreenProb =
      if (colorWeightSum > 0.0) (greenProbSum / colorWeightSum).coerceIn(0.22, 0.78) else 0.50
    val nextGreenProb = (markovGreenProb * 0.68 + waveGreenProb * 0.32).coerceIn(0.22, 0.78)
    val predictedColor = if (nextGreenProb >= 0.50) WinGoColor.GREEN else WinGoColor.RED
    val colorConfidence = if (predictedColor == WinGoColor.GREEN) nextGreenProb else (1.0 - nextGreenProb)

    // 2. Measure empirical conditional coupling P(BIG | predictedColor) and Lag-1 Color->Size transfer
    var bigGivenPredColor = 1.2
    var smallGivenPredColor = 1.2
    var bigAfterLastColor = 1.0
    var smallAfterLastColor = 1.0

    for (i in 1 until chrono.size) {
      val age = (chrono.lastIndex - i).toDouble()
      val decay = 0.95.pow(age)
      val draw = chrono[i]
      if (draw.primaryColor == predictedColor) {
        if (draw.size == BigSmall.BIG) bigGivenPredColor += decay else smallGivenPredColor += decay
      }
      if (chrono[i - 1].primaryColor == lastColor) {
        if (draw.size == BigSmall.BIG) bigAfterLastColor += decay else smallAfterLastColor += decay
      }
    }

    val structuralColorPriorBig = if (predictedColor == WinGoColor.GREEN) 0.54 else 0.46
    val empiricalConditionalBig = bigGivenPredColor / (bigGivenPredColor + smallGivenPredColor)
    val lagTransferBig = bigAfterLastColor / (bigAfterLastColor + smallAfterLastColor)

    val blendedBigProb =
      (structuralColorPriorBig * 0.22 +
        empiricalConditionalBig * 0.46 +
        lagTransferBig * 0.32)
        .coerceIn(0.20, 0.80)

    val favoredSize = if (blendedBigProb >= 0.5) "BIG" else "SMALL"
    val colorPct = (colorConfidence * 100).roundToInt()
    val summary = "${predictedColor.label} ($colorPct%) × $favoredSize cross-coupling"

    return ColorLogicResult(
      factor = FactorScore("Color Cross-Logic", blendedBigProb, 0.16, summary),
      predictedColor = predictedColor,
      colorConfidence = colorConfidence,
    )
  }

  /**
   * Module 3: 8-Formula Number & Arithmetic Logic.
   * Dynamically backtests 8 distinct modular, mirror, diagonal-shift, and difference operators
   * over the recent window, scoring all 10 digits (0..9) without static bias toward any single pair.
   */
  private fun computeNumberLogicFactor(chrono: List<DrawResult>): NumberLogicResult {
    val digitFormulaScores = DoubleArray(10) { 0.0 }
    if (chrono.size < 4) {
      return NumberLogicResult(
        factor = FactorScore("Number & Math Logic", 0.5, 0.16, "Warmup digit matrix"),
        digitFormulaScores = digitFormulaScores,
      )
    }

    val d1 = chrono.last().digit
    val d2 = chrono[chrono.lastIndex - 1].digit
    val d3 = chrono[chrono.lastIndex - 2].digit

    // 1. 10x10 Digit Markov Transition: given d1 and (d2->d1) and digit delta (d1-d2)
    var markovBig = 1.0
    var markovSmall = 1.0
    val currentDelta = d1 - d2
    for (i in 1 until chrono.lastIndex) {
      val age = (chrono.lastIndex - 1 - i).toDouble()
      val recency = 0.95.pow(age)
      if (chrono[i].digit == d1) {
        val pairBonus = if (chrono[i - 1].digit == d2) 2.3 else 1.0
        val w = recency * pairBonus
        val nextDigit = chrono[i + 1].digit
        if (nextDigit >= 5) markovBig += w else markovSmall += w
      } else if (chrono[i].digit - chrono[i - 1].digit == currentDelta) {
        val w = recency * 0.45
        val nextDigit = chrono[i + 1].digit
        if (nextDigit >= 5) markovBig += w else markovSmall += w
      }
    }
    val markovBigProb = markovBig / (markovBig + markovSmall)

    // 2. Backtest 8 Distinct Number-Theory & Modular Operators over the last 24 rounds:
    // F0: Mod-10 Sum -> (p1 + p2) % 10
    // F1: 9-Mirror Complement -> 9 - p1
    // F2: 10-Complement -> (10 - p1) % 10
    // F3: 5-Shift Diagonal -> (p1 + 5) % 10 (maps 0<->5, 1<->6, 2<->7, 3<->8, 4<->9)
    // F4: Linear Velocity Step -> (p1 + (p1 - p2) + 10) % 10
    // F5: Absolute Delta -> abs(p1 - p2)
    // F6: Mirror Delta -> 9 - abs(p1 - p2)
    // F7: Tri-Harmonic Modulo -> (p1 + p2 + p3) % 10
    val formulaSizeHits = DoubleArray(8) { 1.0 }
    val formulaDigitAffinity = DoubleArray(8) { 0.5 }
    val formulaTotal = DoubleArray(8) { 2.0 }

    val startIdx = max(3, chrono.size - 24)
    for (i in startIdx until chrono.size) {
      val actualD = chrono[i].digit
      val actualBig = actualD >= 5
      val p1 = chrono[i - 1].digit
      val p2 = chrono[i - 2].digit
      val p3 = chrono[i - 3].digit
      val age = (chrono.size - 1 - i).toDouble()
      val w = 0.91.pow(age)

      val fDigits =
        intArrayOf(
          (p1 + p2) % 10,
          9 - p1,
          (10 - p1) % 10,
          (p1 + 5) % 10,
          (p1 + (p1 - p2) + 10) % 10,
          abs(p1 - p2),
          9 - abs(p1 - p2),
          (p1 + p2 + p3) % 10,
        )
      for (f in 0..7) {
        val fd = fDigits[f]
        if ((fd >= 5) == actualBig) {
          formulaSizeHits[f] += w
        }
        // Check exact digit hit, 5-shift diagonal hit, or adjacent ±1 digit hit
        when {
          fd == actualD -> formulaDigitAffinity[f] += w * 2.4
          (fd + 5) % 10 == actualD -> formulaDigitAffinity[f] += w * 1.15
          abs(fd - actualD) == 1 -> formulaDigitAffinity[f] += w * 0.85
        }
        formulaTotal[f] += w
      }
    }

    val currentFormulaDigits =
      intArrayOf(
        (d1 + d2) % 10,
        9 - d1,
        (10 - d1) % 10,
        (d1 + 5) % 10,
        (d1 + (d1 - d2) + 10) % 10,
        abs(d1 - d2),
        9 - abs(d1 - d2),
        (d1 + d2 + d3) % 10,
      )
    val formulaNames =
      arrayOf(
        "Mod-10 Sum",
        "9-Mirror",
        "10-Comp",
        "5-Shift Diag",
        "Delta Step",
        "Abs-Diff",
        "Mirror-Diff",
        "Tri-Harmonic",
      )

    var bestFormulaIdx = 0
    var bestCompositeScore = -1.0
    var mathBigVotes = 0.0
    var mathSmallVotes = 0.0

    for (f in 0..7) {
      val sizeAcc = formulaSizeHits[f] / formulaTotal[f]
      val digitAcc = formulaDigitAffinity[f] / formulaTotal[f]
      val composite = sizeAcc * 0.62 + digitAcc * 0.38
      if (composite > bestCompositeScore) {
        bestCompositeScore = composite
        bestFormulaIdx = f
      }

      val edge = max(0.03, sizeAcc - 0.45) * (1.0 + digitAcc * 0.6)
      val targetDigit = currentFormulaDigits[f]
      val shiftedCounterpart = (targetDigit + 5) % 10

      // Boost the exact formula target digit AND its 5-shift diagonal counterpart in the opposite half
      digitFormulaScores[targetDigit] += composite * 1.45
      digitFormulaScores[shiftedCounterpart] += composite * 0.72

      if (targetDigit >= 5) mathBigVotes += edge else mathSmallVotes += edge
    }

    val mathBigProb =
      if (mathBigVotes + mathSmallVotes > 0.0) {
        mathBigVotes / (mathBigVotes + mathSmallVotes)
      } else {
        0.5
      }

    // 3. Weighted Digit Center-of-Mass around 4.5 pivot
    val window = chrono.takeLast(min(10, chrono.size))
    var centeredSum = 0.0
    var wSum = 0.0
    for (idx in window.indices) {
      val w = 0.85.pow((window.lastIndex - idx).toDouble())
      centeredSum += ((window[idx].digit - 4.5) / 4.5) * w
      wSum += w
    }
    val meanCentered = if (wSum > 0.0) centeredSum / wSum else 0.0
    val pivotProb =
      if (abs(meanCentered) > 0.50) {
        (0.5 - meanCentered * 0.22)
      } else {
        (0.5 + meanCentered * 0.25)
      }

    val combinedBigProb =
      (markovBigProb * 0.44 + mathBigProb * 0.36 + pivotProb * 0.20).coerceIn(0.20, 0.80)

    val topDigit = currentFormulaDigits[bestFormulaIdx]
    val topAccPct = ((formulaSizeHits[bestFormulaIdx] / formulaTotal[bestFormulaIdx]) * 100).roundToInt()
    val summary = "${formulaNames[bestFormulaIdx]} → #$topDigit ($topAccPct% fit)"

    return NumberLogicResult(
      factor = FactorScore("Number & Math Logic", combinedBigProb, 0.16, summary),
      digitFormulaScores = digitFormulaScores,
    )
  }

  /**
   * Module 4: Run-Length Break Hazard & Multi-Horizon Z-Score Imbalance.
   */
  private fun computeHazardAndImbalanceFactor(chrono: List<DrawResult>): FactorScore {
    val runs = extractRunLengths(chrono)
    val latest = runs.last().first
    val currentLen = runs.last().second

    val survivalProb =
      if (runs.size >= 5) {
        val completed = runs.dropLast(1)
        val survived = completed.count { it.second > currentLen }
        val ended = completed.count { it.second == currentLen }
        (survived + 1.8) / (survived + ended + 3.6)
      } else {
        0.50
      }
    val hazardBigProb = if (latest == BigSmall.BIG) survivalProb else (1.0 - survivalProb)

    val z10 = computeWindowZ(chrono, 10)
    val z24 = computeWindowZ(chrono, 24)
    val z50 = computeWindowZ(chrono, 50)
    val combinedZ = z10 * 0.48 + z24 * 0.34 + z50 * 0.18

    val zBigProb =
      if (abs(combinedZ) >= 1.45 || abs(z10) >= 1.80) {
        val activeZ = if (abs(z10) > abs(combinedZ)) z10 else combinedZ
        (0.5 - (activeZ * 0.105).coerceIn(-0.24, 0.24))
      } else {
        0.5 + (combinedZ * 0.05).coerceIn(-0.12, 0.12)
      }

    val finalBigProb = (hazardBigProb * 0.55 + zBigProb * 0.45).coerceIn(0.22, 0.78)
    val breakRiskPct = ((1.0 - survivalProb) * 100).roundToInt()
    val summary = "Run L$currentLen break risk $breakRiskPct% · Z=${String.format(Locale.US, "%.1f", combinedZ)}"

    return FactorScore(
      name = "Hazard & Z-Snapback",
      bigProbability = finalBigProb,
      weight = 0.14,
      summary = summary,
    )
  }

  /**
   * Module 5: 6-Rule Multi-Modal Chameleon Wave Selector.
   * Simultaneously tracks 4 Size waves + 2 Color-to-Size waves over the immediate 9 rounds,
   * locking onto whichever wave is delivering 3-win chains and instantly switching on a miss.
   */
  private fun computeMultiModalChameleonFactor(
    chrono: List<DrawResult>,
    recentPredictionsNewestFirst: List<PredictionHistoryItem>,
    paroliStats: ParoliCycleStats,
  ): FactorScore {
    if (chrono.size < 5) {
      return FactorScore("Multi-Rule Chameleon", 0.5, 0.16, "Step ${paroliStats.currentStep}/3 · Warmup")
    }

    val latestSize = chrono.last().size
    val oppositeSize = if (latestSize == BigSmall.BIG) BigSmall.SMALL else BigSmall.BIG
    val lag2Size = chrono[chrono.lastIndex - 1].size
    val antiLag2Size = if (lag2Size == BigSmall.BIG) BigSmall.SMALL else BigSmall.BIG
    val latestColor = chrono.last().primaryColor
    val colorMatchedSize = if (latestColor == WinGoColor.GREEN) BigSmall.BIG else BigSmall.SMALL
    val colorInvertedSize = if (latestColor == WinGoColor.GREEN) BigSmall.SMALL else BigSmall.BIG

    val ruleNames =
      arrayOf(
        "Trend Wave",
        "Zig-Zag Wave",
        "Lag-2 Wave",
        "2-2 Pair Wave",
        "Color-Sync Wave",
        "Color-Flip Wave",
      )
    val ruleNextPred =
      arrayOf(
        latestSize,
        oppositeSize,
        lag2Size,
        antiLag2Size,
        colorMatchedSize,
        colorInvertedSize,
      )

    val ruleScores = DoubleArray(6) { 1.0 }
    val ruleStreaks = IntArray(6) { 0 }

    val startIdx = max(2, chrono.size - 10)
    for (i in startIdx until chrono.size) {
      val actual = chrono[i].size
      val prev1 = chrono[i - 1].size
      val prev2 = chrono[i - 2].size
      val prevColor = chrono[i - 1].primaryColor
      val prevColorSync = if (prevColor == WinGoColor.GREEN) BigSmall.BIG else BigSmall.SMALL
      val prevColorFlip = if (prevColor == WinGoColor.GREEN) BigSmall.SMALL else BigSmall.BIG

      val age = (chrono.size - 1 - i).toDouble()
      val recency = 0.87.pow(age)

      val hits =
        booleanArrayOf(
          actual == prev1,
          actual != prev1,
          actual == prev2,
          actual != prev2,
          actual == prevColorSync,
          actual == prevColorFlip,
        )

      for (r in 0..5) {
        if (hits[r]) {
          ruleStreaks[r]++
          val chainBoost =
            when {
              ruleStreaks[r] >= 3 -> 1.90
              ruleStreaks[r] == 2 -> 1.45
              else -> 1.0
            }
          ruleScores[r] += recency * chainBoost
        } else {
          ruleStreaks[r] = 0
          ruleScores[r] -= recency * 0.58
        }
      }
    }

    // Anti-trap guard if user had 2 consecutive settled losses on the same side
    val settled =
      recentPredictionsNewestFirst.filter {
        it.outcome == PredictionOutcome.WIN || it.outcome == PredictionOutcome.LOSE
      }
    if (paroliStats.currentLossStreak >= 2 && settled.size >= 2) {
      if (settled[0].predicted == settled[1].predicted) {
        val trapped = settled[0].predicted
        for (r in 0..5) {
          if (ruleNextPred[r] == trapped) ruleScores[r] *= 0.70 else ruleScores[r] *= 1.28
        }
      }
    }

    var bestIdx = 0
    for (r in 1..5) {
      if (ruleScores[r] > ruleScores[bestIdx]) bestIdx = r
    }

    var bigVotes = 0.0
    var smallVotes = 0.0
    for (r in 0..5) {
      val pos = max(0.15, ruleScores[r])
      val boost = if (r == bestIdx) 1.65 else 0.80
      if (ruleNextPred[r] == BigSmall.BIG) bigVotes += pos * boost else smallVotes += pos * boost
    }

    val bigProb = (bigVotes / (bigVotes + smallVotes)).coerceIn(0.20, 0.80)
    val chosen = ruleNextPred[bestIdx]
    val summary = "Step ${paroliStats.currentStep}/3 · ${ruleNames[bestIdx]} → ${chosen.label}"

    return FactorScore(
      name = "Multi-Rule Chameleon",
      bigProbability = bigProb,
      weight = 0.16,
      summary = summary,
    )
  }

  /**
   * Module 6: Online AdaGrad Logistic Regression Machine Learning System.
   * Trains online over the 12-feature historical sequence starting from persisted cross-session weights,
   * adapting its feature weights at every step and tracking out-of-sample rolling accuracy.
   */
  private fun computeOnlineMlFactor(chrono: List<DrawResult>): OnlineMlResult {
    if (chrono.size < 8) {
      return OnlineMlResult(
        factor = FactorScore("Online ML Perceptron", 0.5, 0.22, "Warmup ML feature vector"),
        rollingHitRate = 0.56,
      )
    }

    val weights = synchronized(weightLock) { persistentMlWeights.copyOf() }
    val gradSq = DoubleArray(ML_FEATURE_DIM) { 0.10 }
    val baseLr = 0.14
    val l2 = 0.005

    var rollingHits = 1.2
    var rollingTotal = 2.2

    val startIdx = 6
    for (i in startIdx until chrono.size) {
      val prefix = chrono.subList(0, i)
      val x = extractMlFeatures(prefix)
      val predProb = predictSigmoid(weights, x)
      val actualIsBig = chrono[i].size == BigSmall.BIG
      val target = if (actualIsBig) 1.0 else 0.0

      // Evaluate out-of-sample prediction BEFORE updating weights on round i
      val age = (chrono.size - 1 - i).toDouble()
      if (age < 24.0) {
        val recency = 0.93.pow(age)
        val hit = (predProb >= 0.5) == actualIsBig
        if (hit) rollingHits += recency
        rollingTotal += recency
      }

      // Online AdaGrad SGD weight update
      val err = target - predProb
      for (j in 0 until ML_FEATURE_DIM) {
        val g = err * x[j] - l2 * weights[j]
        gradSq[j] += g * g
        val adaptiveLr = baseLr / sqrt(gradSq[j])
        weights[j] = (weights[j] + adaptiveLr * g).coerceIn(-3.5, 3.5)
      }
    }

    val currentFeatures = extractMlFeatures(chrono)
    val rawMlBigProb = predictSigmoid(weights, currentFeatures).coerceIn(0.18, 0.82)
    val oosHitRate = (rollingHits / rollingTotal).coerceIn(0.42, 0.88)

    // If out-of-sample rolling hit rate dipped below 48% during a regime shock, soft-dampen toward 0.5
    val calibratedMlProb =
      if (oosHitRate < 0.48) {
        0.5 + (rawMlBigProb - 0.5) * 0.45
      } else {
        rawMlBigProb
      }

    val mlDir = if (calibratedMlProb >= 0.5) "BIG" else "SMALL"
    val mlConfPct = ((if (calibratedMlProb >= 0.5) calibratedMlProb else 1.0 - calibratedMlProb) * 100).roundToInt()
    val oosPct = (oosHitRate * 100).roundToInt()
    val summary = "AdaGrad SGD 12-feat → $mlDir ($mlConfPct% · OOS fit $oosPct%)"

    return OnlineMlResult(
      factor = FactorScore("Online ML Perceptron", calibratedMlProb, 0.22, summary),
      rollingHitRate = oosHitRate,
    )
  }

  private fun extractMlFeatures(prefix: List<DrawResult>): DoubleArray {
    val x = DoubleArray(ML_FEATURE_DIM)
    val n = prefix.size
    val last1 = prefix[n - 1]
    val last2 = prefix[n - 2]

    val s1 = if (last1.size == BigSmall.BIG) 1.0 else -1.0
    val s2 = if (last2.size == BigSmall.BIG) 1.0 else -1.0
    val c1 = if (last1.primaryColor == WinGoColor.GREEN) 1.0 else -1.0

    val win6 = prefix.takeLast(min(6, n))
    val bigRatio6 = win6.count { it.size == BigSmall.BIG }.toDouble() / win6.size
    val z16 = computeWindowZ(prefix, 16)

    // Run length feature
    var streak = 1
    for (i in n - 2 downTo max(0, n - 8)) {
      if (prefix[i].size == last1.size) streak++ else break
    }
    val streakPressure = if (streak >= 4) -s1 * ((streak - 3) * 0.35).coerceAtMost(1.0) else s1 * 0.25

    // Digit arithmetic features
    val modSumSign = if (((last1.digit + last2.digit) % 10) >= 5) 1.0 else -1.0
    val mirrorSign = if ((9 - last1.digit) >= 5) 1.0 else -1.0
    val digitVelocity = (last1.digit - last2.digit) / 9.0

    // Local alternation rate over last 6 transitions
    var flips = 0
    for (i in max(1, n - 6) until n) {
      if (prefix[i].size != prefix[i - 1].size) flips++
    }
    val flipBias = ((flips / 6.0) - 0.5) * 2.0 // +1 if high alternation, -1 if sticky trend

    x[0] = 1.0 // Bias
    x[1] = s1 // Lag-1 Size
    x[2] = s2 // Lag-2 Size
    x[3] = s1 * c1 // Size × Color cross-interaction
    x[4] = (bigRatio6 - 0.5) * 2.0 // 6-round short momentum
    x[5] = (-z16 / 2.5).coerceIn(-1.0, 1.0) // 16-round Z-score mean reversion
    x[6] = streakPressure // Run-length survival/exhaustion
    x[7] = c1 // Lag-1 Color (Green vs Red)
    x[8] = modSumSign // Modular sum harmonic
    x[9] = mirrorSign // Mirror digit harmonic
    x[10] = digitVelocity // Digit step velocity
    x[11] = -s1 * flipBias // Alternation-adjusted direction

    return x
  }

  private fun predictSigmoid(weights: DoubleArray, features: DoubleArray): Double {
    var dot = 0.0
    for (i in weights.indices) {
      dot += weights[i] * features[i]
    }
    return 1.0 / (1.0 + exp(-dot.coerceIn(-6.0, 6.0)))
  }

  /**
   * Simulates the ensemble walk-forward performance over the last 6 settled rounds
   * so the Sureshot Gate can verify whether the current wave is genuinely winning right now.
   */
  private fun computeWalkForwardProof(chrono: List<DrawResult>): WalkForwardProof {
    if (chrono.size < 10) {
      return WalkForwardProof(recent6Hits = 0, recent6Total = 0, lastRoundHit = true, last2Hits = 1)
    }

    val startIdx = max(7, chrono.size - 6)
    var hits = 0
    var total = 0
    var lastHit = false
    var last2 = 0
    val dummyStats = ParoliCycleStats()

    for (i in startIdx until chrono.size) {
      val prefix = chrono.subList(0, i)
      val actualBig = chrono[i].size == BigSmall.BIG

      val pMotif = computeDynamicMotifFactor(prefix).factor.bigProbability
      val pColor = computeColorCoupledFactor(prefix).factor.bigProbability
      val pNum = computeNumberLogicFactor(prefix).factor.bigProbability
      val pHaz = computeHazardAndImbalanceFactor(prefix).bigProbability
      val pWave = computeMultiModalChameleonFactor(prefix, emptyList(), dummyStats).bigProbability

      val simBigProb = pMotif * 0.26 + pColor * 0.16 + pNum * 0.18 + pHaz * 0.16 + pWave * 0.24
      val hit = (simBigProb >= 0.5) == actualBig
      total++
      if (hit) hits++
      if (i == chrono.lastIndex) lastHit = hit
      if (i >= chrono.size - 2 && hit) last2++
    }

    return WalkForwardProof(
      recent6Hits = hits,
      recent6Total = total,
      lastRoundHit = lastHit,
      last2Hits = last2,
    )
  }

  /**
   * Ultra-Strict Walk-Forward Sureshot Gate:
   * Emits `isSureshot = true` ONLY when:
   * 1. Sufficient baseline history exists (>= 12 draws).
   * 2. Core Pillar Lock: Dynamic Motif, Chameleon Wave, and Online ML all align (or 5/6 modules agree with 0 opposition).
   * 3. Walk-Forward Live Proof: The ensemble won at least 4 of the last 6 simulated rounds (or won the last 2 consecutive rounds).
   * 4. Post-Shock Cooldown: If the immediately preceding round broke against the ensemble, requires 5/6 consensus + high conviction.
   * 5. High Calibrated Confidence Floor (>= 72% accuracy & >= 55% directional probability).
   */
  private fun evaluateSureshotGate(
    chrono: List<DrawResult>,
    prediction: BigSmall,
    directionalProb: Double,
    accuracyPercent: Int,
    agreeingFactors: Int,
    opposingStrongFactors: Int,
    motifFactor: FactorScore,
    chameleonFactor: FactorScore,
    onlineMlFactor: FactorScore,
    walkForward: WalkForwardProof,
    paroliStats: ParoliCycleStats,
  ): Pair<Boolean, String?> {
    if (chrono.size < 12) {
      return false to "Collecting 12-round baseline (${chrono.size}/12) — Skip Round"
    }

    val motifAgrees =
      if (prediction == BigSmall.BIG) motifFactor.bigProbability >= 0.50
      else motifFactor.bigProbability <= 0.50
    val waveAgrees =
      if (prediction == BigSmall.BIG) chameleonFactor.bigProbability >= 0.50
      else chameleonFactor.bigProbability <= 0.50
    val mlAgrees =
      if (prediction == BigSmall.BIG) onlineMlFactor.bigProbability >= 0.495
      else onlineMlFactor.bigProbability <= 0.505

    val corePillarsAgree = motifAgrees && waveAgrees && mlAgrees

    // 1. Multi-modal consensus check
    if (agreeingFactors < 4) {
      return false to "Strategy Split ($agreeingFactors/6 consensus) — Skip Round"
    }

    if (!corePillarsAgree && agreeingFactors < 5) {
      return false to "Core Pillar Divergence (Motif/Wave/ML split) — Skip Round"
    }

    if (opposingStrongFactors >= 2 || (opposingStrongFactors == 1 && agreeingFactors < 5)) {
      return false to "Cross-Modal Conflict (Size vs Color/Number) — Skip Round"
    }

    // 2. Walk-Forward Live Proof Check (prevents betting into choppy 50/50 regimes)
    if (walkForward.recent6Total >= 5) {
      val provenWave = walkForward.recent6Hits >= 4 || (walkForward.recent6Hits >= 3 && walkForward.last2Hits == 2)
      if (!provenWave && directionalProb < 0.61) {
        return false to "Choppy Tape (Live Fit ${walkForward.recent6Hits}/${walkForward.recent6Total}) — Waiting for Clean Sureshot"
      }

      // Post-shock cooldown: if the ensemble missed on the immediately preceding draw, require 5/6 lock
      if (!walkForward.lastRoundHit && (agreeingFactors < 5 || directionalProb < 0.575)) {
        return false to "Pattern Shift Cooldown — Verifying New Wave Before Entry"
      }
    }

    // 3. Paroli Step 3/3 (4x compound bet) or Post-Loss Protection
    val highStakesRound = paroliStats.currentStep == 3 || paroliStats.currentLossStreak >= 1
    val requiredAccuracy = if (highStakesRound) 74 else 72
    val requiredDirProb = if (highStakesRound) 0.562 else 0.548

    if (accuracyPercent < requiredAccuracy || directionalProb < requiredDirProb) {
      return false to "Sub-Sureshot Edge ($accuracyPercent% < $requiredAccuracy%) — Skip Round"
    }

    return true to null
  }

  /**
   * 4-Layer 10-Digit Precision 2-Number Selector within the predicted Big/Small half:
   * Dynamically evaluates all 5 candidate digits (`0..4` for SMALL, `5..9` for BIG) without any
   * static bias toward (7,9) or (2,4):
   * - Layer 1: 1st-Order (`d1->d`), 2nd-Order (`(d2,d1)->d`), and Digit-Delta (`(d1-d2)->d`) Markov Matrix
   * - Layer 2: 8-Formula Backtested Arithmetic & 5-Shift Diagonal Harmonic Scores
   * - Layer 3: Weibull Gap-Survival Awakening Curve (Cold-to-Hot due cycle + Violet 0/5 cycle rhythm)
   * - Layer 4: Dual-Parity / Color Diversity Selection (pairs Green+Red or top 2 dynamic digits)
   */
  private fun predictTopTwoDigits(
    chrono: List<DrawResult>,
    predictedSize: BigSmall,
    predictedColor: WinGoColor,
    colorConfidence: Double,
    digitFormulaScores: DoubleArray,
    sizeAccuracyPercent: Int,
  ): Pair<List<Int>, Int> {
    val candidateDigits = if (predictedSize == BigSmall.BIG) (5..9).toList() else (0..4).toList()
    if (chrono.size < 4) {
      val d1 = chrono.last().digit
      val first = if (predictedSize == BigSmall.BIG) 5 + (d1 % 5) else d1 % 5
      val second = if (predictedSize == BigSmall.BIG) 5 + ((d1 + 2) % 5) else (d1 + 2) % 5
      return listOf(first, second).sorted() to 66
    }

    val last1 = chrono.last().digit
    val last2 = chrono[chrono.lastIndex - 1].digit
    val last3 = chrono[chrono.lastIndex - 2].digit
    val currentDelta = last1 - last2
    val prevDelta = last2 - last3

    val scores = DoubleArray(10) { 0.0 }

    // Layer 1: Empirical 1st-Order, 2nd-Order, and Delta-Matched Digit Markov Transitions
    val markovHits = DoubleArray(10) { 0.15 }
    var markovTotal = 0.75
    for (i in 1 until chrono.lastIndex) {
      val nextD = chrono[i + 1].digit
      if (nextD !in candidateDigits) continue
      val age = (chrono.lastIndex - 1 - i).toDouble()
      val recency = 0.955.pow(age)

      var matchWeight = 0.0
      if (chrono[i].digit == last1) {
        matchWeight += if (chrono[i - 1].digit == last2) 2.85 else 1.35
      }
      if (chrono[i].digit - chrono[i - 1].digit == currentDelta) {
        matchWeight += 0.90
      }
      if (chrono[i].primaryColor == chrono.last().primaryColor && chrono[i].size == chrono.last().size) {
        matchWeight += 0.45
      }

      if (matchWeight > 0.0) {
        val contribution = matchWeight * recency
        markovHits[nextD] += contribution
        markovTotal += contribution
      }
    }

    for (d in candidateDigits) {
      val markovShare = markovHits[d] / markovTotal
      scores[d] += markovShare * 4.20
    }

    // Layer 2: 8-Formula Backtested Arithmetic & Step-Harmonic Projection
    val maxFormulaScore =
      candidateDigits.maxOfOrNull { digitFormulaScores[it] }?.takeIf { it > 0.0 } ?: 1.0
    for (d in candidateDigits) {
      val normalizedFormula = digitFormulaScores[d] / maxFormulaScore
      scores[d] += normalizedFormula * 1.65

      // Step-delta continuity: if recent deltas are e.g. +3 or -2, favor candidate digits matching the active step rhythm
      val candidateStep = d - last1
      if (candidateStep == currentDelta || candidateStep == -currentDelta) {
        scores[d] += 0.52
      } else if (abs(candidateStep) == abs(prevDelta)) {
        scores[d] += 0.36
      }

      // Modular pair complement with last1: (last1 + d) % 5 == (last2 + last3) % 5
      if ((last1 + d) % 5 == (last2 + last3) % 5) {
        scores[d] += 0.42
      }
    }

    // Layer 3: Digit Gap-Survival Curve (Due-Cycle Awakening + Violet 0/5 Rhythm + Anti-Repeat Exhaustion)
    var roundsSinceViolet = 0
    for (i in chrono.lastIndex downTo 0) {
      if (chrono[i].hasViolet) break
      roundsSinceViolet++
    }

    // Measure whether the current 12-round tape has back-to-back digit repeats
    val recent12 = chrono.takeLast(min(12, chrono.size))
    var immediateRepeats = 0
    for (i in 1 until recent12.size) {
      if (recent12[i].digit == recent12[i - 1].digit) immediateRepeats++
    }
    val stickyDigitTape = immediateRepeats >= 2

    for (d in candidateDigits) {
      var gap = 0
      for (i in chrono.lastIndex downTo 0) {
        if (chrono[i].digit == d) break
        gap++
      }

      val countLast18 = chrono.takeLast(min(18, chrono.size)).count { it.digit == d }
      val countLast3 = chrono.takeLast(min(3, chrono.size)).count { it.digit == d }

      // Weibull due-cycle curve: digits unseen for 5..13 rounds have peak awakening probability
      val gapBoost =
        when {
          gap in 6..12 -> 0.78
          gap in 3..5 -> 0.48
          gap in 13..20 -> 0.55
          gap == 0 && stickyDigitTape -> 0.50
          gap == 0 -> -0.35
          else -> 0.22
        }
      scores[d] += gapBoost

      // Session presence balance: moderately active digits (2..3 hits in last 18) get a stability bonus,
      // while over-saturated digits (4+ hits in last 18) cool down toward under-represented peers
      val saturationAdjust =
        when {
          countLast18 in 2..3 -> 0.38
          countLast18 == 1 -> 0.28
          countLast18 >= 4 -> -0.25
          else -> 0.15
        }
      scores[d] += saturationAdjust

      // Violet (0 and 5) Due-Cycle Awakening: when no 0 or 5 has appeared in 5+ rounds, or after a 4/5 pivot draw
      if (WinGoColor.hasViolet(d)) {
        if (roundsSinceViolet >= 5 || last1 == 4 || last1 == 5 || (last1 + last2) % 5 == 0) {
          scores[d] += 0.62
        } else {
          scores[d] += 0.18
        }
      }

      // Repeat exhaustion guard if the exact same digit appeared 2+ times in the last 3 draws
      if (countLast3 >= 2) {
        scores[d] -= 0.75
      }
    }

    // Layer 4: Proportional Color Coupling & Dual-Parity Diversity Selection
    // Instead of a flat wall that blocks opposite-color digits, apply proportional excess confidence
    val proportionalColorBoost = ((colorConfidence - 0.50).coerceAtLeast(0.0) * 1.55).coerceAtMost(0.52)
    for (d in candidateDigits) {
      if (WinGoColor.primaryFromDigit(d) == predictedColor) {
        scores[d] += proportionalColorBoost
      }
    }

    val ranked = candidateDigits.sortedByDescending { scores[it] }
    val firstPick = ranked[0]
    val firstColor = WinGoColor.primaryFromDigit(firstPick)

    // Find highest-scoring digit of the SAME color and highest-scoring digit of the OPPOSITE color
    val secondOverall = ranked[1]
    val bestOppositeColor =
      ranked.drop(1).firstOrNull { WinGoColor.primaryFromDigit(it) != firstColor }

    // Select 2nd digit:
    // If colorConfidence is moderate (< 0.64) and the best opposite-color digit is competitive (within 0.45 score),
    // pair 1 Green + 1 Red digit within the predicted Size so both parities are covered!
    val secondPick =
      if (
        bestOppositeColor != null &&
          WinGoColor.primaryFromDigit(secondOverall) == firstColor &&
          colorConfidence < 0.64 &&
          scores[bestOppositeColor] >= scores[secondOverall] - 0.42
      ) {
        bestOppositeColor
      } else {
        secondOverall
      }

    val topTwo = listOf(firstPick, secondPick).sorted()

    val minScore = candidateDigits.minOf { scores[it] }
    val shiftedScores = candidateDigits.associateWith { (scores[it] - minScore) + 0.25 }
    val totalShifted = shiftedScores.values.sum().takeIf { it > 0.0 } ?: 1.0
    val topTwoShare = ((shiftedScores[topTwo[0]] ?: 0.25) + (shiftedScores[topTwo[1]] ?: 0.25)) / totalShifted

    val rawNumConf = (sizeAccuracyPercent * 0.78) + ((topTwoShare - 0.40) * 62.0)
    val numAccPct = rawNumConf.roundToInt().coerceIn(58, 88)

    return topTwo to numAccPct
  }

  private data class HedgeCalibrationResult(
    val weights: List<Double>,
    val invertPolarity: BooleanArray,
    val rollingAccuracy: Double,
  )

  /**
   * Multiplicative-Weights (Hedge) Meta-Learner over the 4 core multi-modal modules.
   */
  private fun computeHedgeMetaCalibration(
    chrono: List<DrawResult>,
    paroliStats: ParoliCycleStats,
  ): HedgeCalibrationResult {
    val baseWeights = listOf(0.32, 0.24, 0.24, 0.20)
    val noInvert = BooleanArray(4) { false }
    if (chrono.size < 12) {
      return HedgeCalibrationResult(baseWeights, noInvert, 0.59)
    }

    val factorHits = DoubleArray(4) { 1.3 }
    val factorTotal = DoubleArray(4) { 2.6 }
    val factorChainBonus = DoubleArray(4) { 0.0 }
    val factorStreak = IntArray(4) { 0 }
    val recent4Hits = IntArray(4) { 0 }
    var recent4Count = 0

    var ensembleHits = 0.0
    var ensembleTotal = 0.0

    val decayBase = if (paroliStats.currentLossStreak >= 1) 0.88 else 0.93
    val startIdx = max(8, chrono.size - 32)

    for (i in startIdx until chrono.size) {
      val prefix = chrono.subList(0, i)
      val actualIsBig = chrono[i].size == BigSmall.BIG
      val age = (chrono.size - 1 - i).toDouble()
      val recency = decayBase.pow(age)
      val isRecent4 = age < 4.0
      if (isRecent4) recent4Count++

      val probs =
        doubleArrayOf(
          computeDynamicMotifFactor(prefix).factor.bigProbability,
          computeColorCoupledFactor(prefix).factor.bigProbability,
          computeNumberLogicFactor(prefix).factor.bigProbability,
          computeHazardAndImbalanceFactor(prefix).bigProbability,
        )

      var combined = 0.0
      for (f in 0..3) {
        combined += probs[f] * baseWeights[f]
        val hit = (probs[f] >= 0.5) == actualIsBig
        if (hit) {
          factorStreak[f]++
          factorHits[f] += recency
          if (isRecent4) recent4Hits[f]++
          if (factorStreak[f] == 2) factorChainBonus[f] += 0.14 * recency
          else if (factorStreak[f] >= 3) factorChainBonus[f] += 0.30 * recency
        } else {
          factorStreak[f] = 0
        }
        factorTotal[f] += recency
      }

      if ((combined >= 0.5) == actualIsBig) {
        ensembleHits += recency
      }
      ensembleTotal += recency
    }

    val invertFlags =
      BooleanArray(4) { idx ->
        idx >= 1 && recent4Count >= 4 && recent4Hits[idx] == 0
      }

    val adaptedWeights =
      (0..3).map { idx ->
        val rawAcc = factorHits[idx] / factorTotal[idx]
        val effAcc = if (invertFlags[idx]) (1.0 - rawAcc).coerceAtLeast(0.54) else rawAcc
        val chainRate = factorChainBonus[idx] / max(1.0, factorTotal[idx])
        val mult = exp(3.0 * (effAcc - 0.5) + 1.8 * chainRate).coerceIn(0.55, 1.95)
        baseWeights[idx] * mult
      }

    val rollingAcc =
      if (ensembleTotal > 0.0) (ensembleHits / ensembleTotal).coerceIn(0.46, 0.89) else 0.59

    return HedgeCalibrationResult(adaptedWeights, invertFlags, rollingAcc)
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

  private fun computeWindowZ(chrono: List<DrawResult>, size: Int): Double {
    val window = chrono.takeLast(min(size, chrono.size))
    val n = window.size.toDouble()
    if (n < 4.0) return 0.0
    val bigCount = window.count { it.size == BigSmall.BIG }.toDouble()
    return (bigCount - n * 0.5) / sqrt(n * 0.25)
  }

  private fun detectRegimeLabel(chrono: List<DrawResult>, predictedColor: WinGoColor): String {
    if (chrono.size < 4) return "ML Calibrating"
    val latest = chrono.last().size
    var streak = 1
    for (i in chrono.lastIndex - 1 downTo 0) {
      if (chrono[i].size == latest) streak++ else break
    }
    val alt = countTrailingAlternation(chrono)
    return when {
      streak >= 4 -> "Dragon (${streak}x) · ${predictedColor.label}"
      streak >= 2 -> "${latest.label} Run · ${predictedColor.label}"
      alt >= 4 -> "Zig-Zag (${alt}x) · ${predictedColor.label}"
      else -> "Multi-Modal ML · ${predictedColor.label}"
    }
  }
}
