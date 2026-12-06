package com.example

import com.example.data.network.WinGoHistoryParser
import com.example.domain.BigSmallPredictionEngine
import com.example.model.BigSmall
import com.example.model.DrawResult
import com.example.model.ParoliCycleStats
import com.example.model.PredictionHistoryItem
import com.example.model.PredictionOutcome
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test

class WinGoEngineAndParserTest {

  private val engine = BigSmallPredictionEngine()

  @Test
  fun parserHandlesNestedDataListAndMixedNumberTypes() {
    val sampleJson =
      """
      {
        "code": 0,
        "msg": "Succeed",
        "serviceTime": 1764950405000,
        "data": {
          "list": [
            {"issueNumber": "20261205100010510", "number": "7", "color": "green"},
            {"issueNumber": "20261205100010511", "number": 3, "color": "red"},
            {"issueNumber": "20261205100010509", "number": "0", "color": "red,violet"}
          ]
        }
      }
      """.trimIndent()

    val payload = WinGoHistoryParser.parse(sampleJson)
    assertEquals(1764950405000L, payload.serverTimeMs)
    assertEquals(3, payload.draws.size)
    assertEquals("20261205100010511", payload.draws[0].issueNumber)
    assertEquals(3, payload.draws[0].digit)
    assertEquals(BigSmall.SMALL, payload.draws[0].size)

    assertEquals("20261205100010510", payload.draws[1].issueNumber)
    assertEquals(7, payload.draws[1].digit)
    assertEquals(BigSmall.BIG, payload.draws[1].size)

    assertEquals("20261205100010512", WinGoHistoryParser.nextIssueNumber(payload.draws[0].issueNumber))
  }

  @Test
  fun engineProducesDeterministicSureshotAndValidTwoNumberPrediction() {
    val digitsChrono = listOf(7, 2, 8, 1, 6, 3, 9, 0, 7, 4, 8, 2, 6, 1, 7, 2)
    val drawsNewestFirst =
      digitsChrono.mapIndexed { idx, digit ->
        DrawResult(issueNumber = "20261205100010${500 + idx}", digit = digit)
      }.reversed()

    val first = engine.predict(drawsNewestFirst, "20261205100010516", nowMs = 1_000L)
    val second = engine.predict(drawsNewestFirst, "20261205100010516", nowMs = 1_000L)

    assertEquals(first, second)
    assertEquals(BigSmall.BIG, first.prediction)
    assertTrue("Clean alternating wave must qualify as Sureshot", first.isSureshot)
    assertTrue("Accuracy should be calibrated in [54, 94], got ${first.accuracyPercent}", first.accuracyPercent in 54..94)
    assertEquals(6, first.factors.size)
    assertNotNull(first.patternInsight)

    // Verify 2-number prediction matches predicted BIG/SMALL size and has 2 distinct digits
    assertEquals(2, first.predictedNumbers.size)
    assertEquals(2, first.predictedNumbers.toSet().size)
    assertTrue(first.predictedNumbers.all { it in 5..9 })
    assertTrue(first.numberAccuracyPercent in 38..88)
  }

  @Test
  fun engineSelectsDiverseTwoNumbersAcrossAllFiveDigitsInBigAndSmall() {
    // Verify that BIG predictions do not hardcode only (7, 9) and SMALL predictions do not hardcode only (2, 4)
    val bigSequences =
      listOf(
        // Sequence where 2->6 and 1->5 transitions + Red/Violet due cycles favor 5, 6, or 8
        listOf(1, 5, 2, 6, 3, 8, 1, 5, 2, 6, 0, 5, 2, 6, 1, 5, 2),
        // Sequence where 3->8 and 4->6 transitions dominate
        listOf(4, 6, 3, 8, 4, 6, 3, 8, 2, 6, 3, 8, 4, 6, 3, 8, 3),
        // Sequence where 0->7 and 2->9 transitions dominate
        listOf(0, 7, 2, 9, 0, 7, 2, 9, 1, 7, 2, 9, 0, 7, 2, 9, 0),
      )

    val observedBigDigits = mutableSetOf<Int>()
    val observedBigPairs = mutableSetOf<List<Int>>()
    for ((seqIdx, digitsChrono) in bigSequences.withIndex()) {
      val drawsNewestFirst =
        digitsChrono.mapIndexed { idx, d ->
          DrawResult("2026120510007${seqIdx}${100 + idx}", d)
        }.reversed()
      val res = engine.predict(drawsNewestFirst, "2026120510007${seqIdx}199")
      assertEquals(BigSmall.BIG, res.prediction)
      assertTrue(res.predictedNumbers.all { it in 5..9 })
      observedBigDigits.addAll(res.predictedNumbers)
      observedBigPairs.add(res.predictedNumbers)
    }
    assertTrue(
      "BIG 2-number predictions must include digits beyond {7, 9} (e.g., 5, 6, 8), got $observedBigDigits",
      observedBigDigits.any { it in listOf(5, 6, 8) },
    )
    assertTrue(
      "BIG 2-number predictions must vary across different digit patterns, got $observedBigPairs",
      observedBigPairs.size >= 2,
    )

    val smallSequences =
      listOf(
        // Sequence where 6->1 and 8->3 transitions favor 1 and 3
        listOf(6, 1, 8, 3, 6, 1, 8, 3, 7, 1, 8, 3, 6, 1, 8, 3, 6),
        // Sequence where 5->0 and 7->1 transitions favor 0 and 1
        listOf(5, 0, 7, 1, 5, 0, 7, 1, 9, 0, 7, 1, 5, 0, 7, 1, 5),
        // Sequence where 9->2 and 8->4 transitions favor 2 and 4
        listOf(9, 2, 8, 4, 9, 2, 8, 4, 7, 2, 8, 4, 9, 2, 8, 4, 8),
      )

    val observedSmallDigits = mutableSetOf<Int>()
    val observedSmallPairs = mutableSetOf<List<Int>>()
    for ((seqIdx, digitsChrono) in smallSequences.withIndex()) {
      val drawsNewestFirst =
        digitsChrono.mapIndexed { idx, d ->
          DrawResult("2026120510008${seqIdx}${100 + idx}", d)
        }.reversed()
      val res = engine.predict(drawsNewestFirst, "2026120510008${seqIdx}199")
      assertEquals(BigSmall.SMALL, res.prediction)
      assertTrue(res.predictedNumbers.all { it in 0..4 })
      observedSmallDigits.addAll(res.predictedNumbers)
      observedSmallPairs.add(res.predictedNumbers)
    }
    assertTrue(
      "SMALL 2-number predictions must include digits beyond {2, 4} (e.g., 0, 1, 3), got $observedSmallDigits",
      observedSmallDigits.any { it in listOf(0, 1, 3) },
    )
    assertTrue(
      "SMALL 2-number predictions must vary across different digit patterns, got $observedSmallPairs",
      observedSmallPairs.size >= 2,
    )
  }

  @Test
  fun engineSkipsWarmupAndChoppyConflictingRoundsForSureshotSafety() {
    val shortDraws =
      listOf(7, 2, 8, 1, 6).mapIndexed { idx, digit ->
        DrawResult(issueNumber = "20261205100050${100 + idx}", digit = digit)
      }.reversed()

    val warmupResult = engine.predict(shortDraws, "20261205100050105")
    assertFalse("Warmup rounds (< 12 draws) must not emit a Sureshot", warmupResult.isSureshot)
    assertTrue(!warmupResult.skipReason.isNullOrBlank())

    // Irregular regime-breaking sequence where an alternating wave suddenly breaks into a 2-1-3 chop
    val choppyDigits = listOf(7, 2, 8, 1, 6, 3, 7, 8, 2, 6, 7, 9, 1, 2, 8)
    val choppyDraws =
      choppyDigits.mapIndexed { idx, digit ->
        DrawResult(issueNumber = "20261205100055${100 + idx}", digit = digit)
      }.reversed()
    val choppyResult = engine.predict(choppyDraws, "20261205100055115")
    assertFalse("Choppy / post-shock rounds must be skipped by the Sureshot gate", choppyResult.isSureshot)
    assertTrue(!choppyResult.skipReason.isNullOrBlank())
  }

  @Test
  fun enginePredictsSmallAndValidSmallTwoNumbersOnAlternatingBigEndingSequence() {
    val digitsChrono = listOf(2, 7, 1, 8, 3, 6, 0, 9, 4, 7, 2, 8, 1, 6, 2, 7)
    val drawsNewestFirst =
      digitsChrono.mapIndexed { idx, digit ->
        DrawResult(issueNumber = "20261205100020${100 + idx}", digit = digit)
      }.reversed()

    val result = engine.predict(drawsNewestFirst, "20261205100020116")
    assertEquals(BigSmall.SMALL, result.prediction)
    assertEquals(2, result.predictedNumbers.size)
    assertEquals(2, result.predictedNumbers.toSet().size)
    assertTrue("Predicted SMALL numbers must be in 0..4, got ${result.predictedNumbers}", result.predictedNumbers.all { it in 0..4 })
    assertTrue(result.accuracyPercent in 54..94)
  }

  @Test
  fun onlineMlSystemLearnsAndIncrementsGenerationAcrossSettledDraws() {
    val customEngine = BigSmallPredictionEngine()
    val digitsChrono = listOf(7, 2, 8, 1, 6, 3, 9, 0, 7, 4, 8, 2, 6, 1, 7, 2, 8)
    val drawsNewestFirst =
      digitsChrono.mapIndexed { idx, digit ->
        DrawResult(issueNumber = "20261205100060${100 + idx}", digit = digit)
      }.reversed()

    assertEquals(1, customEngine.getPersistedMlState().second)
    val updated = customEngine.updateOnlineMlFromSettledDraw(drawsNewestFirst)
    assertEquals(2, updated.second)
    assertEquals(BigSmallPredictionEngine.ML_FEATURE_DIM, updated.first.size)
    assertEquals(2, customEngine.getPersistedMlState().second)
  }

  @Test
  fun paroliCycleStatsCountsThreeConsecutiveWinsAndNumberHits() {
    val historyNewestFirst =
      listOf(
        PredictionHistoryItem("107", BigSmall.BIG, listOf(5, 7), 76, 8, BigSmall.BIG, PredictionOutcome.WIN, 7L, 7L),
        PredictionHistoryItem("106", BigSmall.SMALL, listOf(1, 3), 74, 2, BigSmall.SMALL, PredictionOutcome.WIN, 6L, 6L),
        PredictionHistoryItem("105", BigSmall.BIG, listOf(6, 8), 72, 1, BigSmall.SMALL, PredictionOutcome.LOSE, 5L, 5L),
        PredictionHistoryItem("104", BigSmall.SMALL, listOf(0, 4), 75, 3, BigSmall.SMALL, PredictionOutcome.WIN, 4L, 4L),
        PredictionHistoryItem("103", BigSmall.BIG, listOf(6, 9), 81, 9, BigSmall.BIG, PredictionOutcome.WIN, 3L, 3L),
        PredictionHistoryItem("102", BigSmall.SMALL, listOf(1, 2), 77, 0, BigSmall.SMALL, PredictionOutcome.WIN, 2L, 2L),
        PredictionHistoryItem("101", BigSmall.BIG, listOf(7, 8), 79, 8, BigSmall.BIG, PredictionOutcome.WIN, 1L, 1L),
      )

    val stats = ParoliCycleStats.fromHistoryNewestFirst(historyNewestFirst)
    assertEquals(1, stats.completedThreeWinCycles)
    assertEquals(2, stats.currentWinChain)
    assertEquals(3, stats.currentStep)
    assertEquals(4, stats.compoundMultiplier)
    assertEquals(4, stats.bestWinStreak)
    assertEquals(2, stats.numberHitsCount)
    assertTrue(historyNewestFirst[4].isNumberHit)
    assertTrue(historyNewestFirst[6].isNumberHit)
    assertTrue("Period 103 should be marked as a completed 3-win cycle", "103" in stats.cycleWinPeriods)
    assertEquals("3/3 ★ CYCLE WIN", stats.stepLabelsByPeriod["103"])

    val draws =
      listOf(2, 6, 3, 7, 8, 1, 4, 9, 1, 8, 2, 7, 3, 8).mapIndexed { idx, digit ->
        DrawResult("20261205100040${100 + idx}", digit)
      }.reversed()
    val paroliPred = engine.predict(draws, "20261205100040114", recentPredictionsNewestFirst = historyNewestFirst)
    assertEquals(3, paroliPred.paroliStep)
    assertTrue(paroliPred.factors.any { it.summary.contains("Step 3/3") })
    assertTrue(paroliPred.factors.last().summary.contains("AdaGrad SGD"))
  }
}
