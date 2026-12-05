package com.example

import com.example.data.network.WinGoHistoryParser
import com.example.domain.BigSmallPredictionEngine
import com.example.model.BigSmall
import com.example.model.DrawResult
import com.example.model.ParoliCycleStats
import com.example.model.PredictionHistoryItem
import com.example.model.PredictionOutcome
import org.junit.Assert.assertEquals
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
  fun engineDetectsZigZagAndOutputsSixCalibratedParoliFactors() {
    val digitsChrono = listOf(7, 2, 8, 1, 6, 3, 9, 0, 7, 4, 8, 2, 6, 1, 7, 2)
    val drawsNewestFirst =
      digitsChrono.mapIndexed { idx, digit ->
        DrawResult(issueNumber = "20261205100010${500 + idx}", digit = digit)
      }.reversed()

    val first = engine.predict(drawsNewestFirst, "20261205100010516", nowMs = 1_000L)
    val second = engine.predict(drawsNewestFirst, "20261205100010516", nowMs = 1_000L)

    assertEquals(first, second)
    assertEquals(BigSmall.BIG, first.prediction)
    assertTrue("Accuracy should be calibrated in [54, 91], got ${first.accuracyPercent}", first.accuracyPercent in 54..91)
    assertEquals(6, first.factors.size)
    assertNotNull(first.patternInsight)
    assertTrue(first.patternInsight!!.patternName.contains("Zig-Zag"))
  }

  @Test
  fun engineDetectsDoublePairCycleContinuation() {
    val digitsChrono = listOf(1, 7, 2, 8, 6, 2, 3, 7, 8, 1, 4, 7)
    val drawsNewestFirst =
      digitsChrono.mapIndexed { idx, digit ->
        DrawResult(issueNumber = "20261205100030${100 + idx}", digit = digit)
      }.reversed()

    val result = engine.predict(drawsNewestFirst, "20261205100030112")
    assertNotNull(result.patternInsight)
    assertTrue(result.patternInsight!!.patternName.contains("2-2 Pair"))
  }

  @Test
  fun engineTriggersBreakOnExtendedDragonStreak() {
    val digitsChrono = listOf(2, 6, 3, 7, 1, 8, 9, 7, 8, 6, 9, 8)
    val drawsNewestFirst =
      digitsChrono.mapIndexed { idx, digit ->
        DrawResult(issueNumber = "20261205100020${100 + idx}", digit = digit)
      }.reversed()

    val result = engine.predict(drawsNewestFirst, "20261205100020112")
    assertEquals(BigSmall.SMALL, result.prediction)
    assertTrue(result.patternInsight?.isBreakSignal == true)
    assertTrue(result.accuracyPercent in 54..91)
  }

  @Test
  fun paroliCycleStatsCountsThreeConsecutiveWinsAsOneCycleWin() {
    // Chronological order (oldest -> newest):
    // 101: WIN (Step 1/3)
    // 102: WIN (Step 2/3)
    // 103: WIN (Step 3/3 -> ★ CYCLE WIN #1, resets chain to 0)
    // 104: WIN (Step 1/3)
    // 105: LOSE (Step 2/3 RESET, resets chain to 0)
    // 106: WIN (Step 1/3)
    // 107: WIN (Step 2/3 -> next active step should be Step 3/3 · 4x!)
    val historyNewestFirst =
      listOf(
        PredictionHistoryItem("107", BigSmall.BIG, 72, 8, BigSmall.BIG, PredictionOutcome.WIN, 7L, 7L),
        PredictionHistoryItem("106", BigSmall.SMALL, 70, 2, BigSmall.SMALL, PredictionOutcome.WIN, 6L, 6L),
        PredictionHistoryItem("105", BigSmall.BIG, 64, 1, BigSmall.SMALL, PredictionOutcome.LOSE, 5L, 5L),
        PredictionHistoryItem("104", BigSmall.SMALL, 66, 3, BigSmall.SMALL, PredictionOutcome.WIN, 4L, 4L),
        PredictionHistoryItem("103", BigSmall.BIG, 75, 9, BigSmall.BIG, PredictionOutcome.WIN, 3L, 3L),
        PredictionHistoryItem("102", BigSmall.SMALL, 68, 0, BigSmall.SMALL, PredictionOutcome.WIN, 2L, 2L),
        PredictionHistoryItem("101", BigSmall.BIG, 67, 8, BigSmall.BIG, PredictionOutcome.WIN, 1L, 1L),
      )

    val stats = ParoliCycleStats.fromHistoryNewestFirst(historyNewestFirst)
    assertEquals(1, stats.completedThreeWinCycles)
    assertEquals(2, stats.currentWinChain)
    assertEquals(3, stats.currentStep)
    assertEquals(4, stats.compoundMultiplier)
    assertEquals(4, stats.bestWinStreak)
    assertTrue("Period 103 should be marked as a completed 3-win cycle", "103" in stats.cycleWinPeriods)
    assertEquals("3/3 ★ CYCLE WIN", stats.stepLabelsByPeriod["103"])

    val draws =
      listOf(2, 6, 3, 7, 8, 1, 4, 9, 1, 8).mapIndexed { idx, digit ->
        DrawResult("20261205100040${100 + idx}", digit)
      }.reversed()
    val paroliPred = engine.predict(draws, "20261205100040110", recentPredictionsNewestFirst = historyNewestFirst)
    assertEquals(3, paroliPred.paroliStep)
    assertTrue(paroliPred.factors.last().summary.contains("Step 3/3 (4x)"))
  }
}
