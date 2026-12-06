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
    assertTrue("Accuracy should be calibrated in [54, 94], got ${first.accuracyPercent}", first.accuracyPercent in 54..94)
    assertEquals(6, first.factors.size)
    assertNotNull(first.patternInsight)

    // Verify 2-number prediction matches predicted BIG/SMALL size and has 2 distinct digits
    assertEquals(2, first.predictedNumbers.size)
    assertEquals(2, first.predictedNumbers.toSet().size)
    assertTrue(first.predictedNumbers.all { it in 5..9 })
    assertTrue(first.numberAccuracyPercent in 38..84)
  }

  @Test
  fun engineSkipsWarmupRoundsWithTooFewDraws() {
    val shortDraws =
      listOf(7, 2, 8, 1, 6).mapIndexed { idx, digit ->
        DrawResult(issueNumber = "20261205100050${100 + idx}", digit = digit)
      }.reversed()

    val result = engine.predict(shortDraws, "20261205100050105")
    assertFalse("Warmup rounds (< 12 draws) must not emit a Sureshot", result.isSureshot)
    assertTrue(!result.skipReason.isNullOrBlank())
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
    // Chronological order (oldest -> newest):
    // 101: WIN (Step 1/3) + Number Hit (8 in [7, 8])
    // 102: WIN (Step 2/3)
    // 103: WIN (Step 3/3 -> ★ CYCLE WIN #1, resets chain to 0) + Number Hit (9 in [6, 9])
    // 104: WIN (Step 1/3)
    // 105: LOSE (Step 2/3 RESET, resets chain to 0)
    // 106: WIN (Step 1/3)
    // 107: WIN (Step 2/3 -> next active step should be Step 3/3 · 4x!)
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
