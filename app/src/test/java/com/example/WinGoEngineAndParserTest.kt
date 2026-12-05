package com.example

import com.example.data.network.WinGoHistoryParser
import com.example.domain.BigSmallPredictionEngine
import com.example.model.BigSmall
import com.example.model.DrawResult
import com.example.model.MartingaleStats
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
  fun engineDetectsZigZagAndOutputsSixCalibratedFactors() {
    val digitsChrono = listOf(7, 2, 8, 1, 6, 3, 9, 0, 7, 4, 8, 2, 6, 1, 7, 2)
    val drawsNewestFirst =
      digitsChrono.mapIndexed { idx, digit ->
        DrawResult(issueNumber = "20261205100010${500 + idx}", digit = digit)
      }.reversed()

    val first = engine.predict(drawsNewestFirst, "20261205100010516", nowMs = 1_000L)
    val second = engine.predict(drawsNewestFirst, "20261205100010516", nowMs = 1_000L)

    assertEquals(first, second)
    assertEquals(BigSmall.BIG, first.prediction)
    assertTrue("Accuracy should be calibrated in [53, 89], got ${first.accuracyPercent}", first.accuracyPercent in 53..89)
    assertEquals(6, first.factors.size)
    assertNotNull(first.patternInsight)
    assertTrue(first.patternInsight!!.patternName.contains("Zig-Zag"))
  }

  @Test
  fun engineDetectsDoublePairCycleContinuation() {
    // Ends in BB - SS - B -> expects pair completion (B)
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
    assertTrue(result.accuracyPercent in 53..89)
  }

  @Test
  fun martingaleStatsComputesLevelsStreaksAndRecoveryRate() {
    // Newest first: LOSE, LOSE (open L3), WIN, LOSE, WIN, WIN
    val historyNewestFirst =
      listOf(
        PredictionHistoryItem("106", BigSmall.BIG, 65, 2, BigSmall.SMALL, PredictionOutcome.LOSE, 6L, 6L),
        PredictionHistoryItem("105", BigSmall.BIG, 64, 1, BigSmall.SMALL, PredictionOutcome.LOSE, 5L, 5L),
        PredictionHistoryItem("104", BigSmall.SMALL, 66, 3, BigSmall.SMALL, PredictionOutcome.WIN, 4L, 4L),
        PredictionHistoryItem("103", BigSmall.BIG, 62, 4, BigSmall.SMALL, PredictionOutcome.LOSE, 3L, 3L),
        PredictionHistoryItem("102", BigSmall.SMALL, 63, 0, BigSmall.SMALL, PredictionOutcome.WIN, 2L, 2L),
        PredictionHistoryItem("101", BigSmall.BIG, 67, 8, BigSmall.BIG, PredictionOutcome.WIN, 1L, 1L),
      )

    val stats = MartingaleStats.fromHistoryNewestFirst(historyNewestFirst)
    assertEquals(2, stats.currentLossStreak)
    assertEquals(3, stats.currentLevel)
    assertEquals(2, stats.maxLossStreak)
    assertEquals(3, stats.totalCycles)
    assertEquals(3, stats.cyclesWonWithinThree)
    assertEquals(100, stats.withinThreeRatePercent)

    val draws =
      listOf(2, 6, 3, 7, 8, 1, 4, 2, 1, 2).mapIndexed { idx, digit ->
        DrawResult("20261205100040${100 + idx}", digit)
      }.reversed()
    val recoveryPred = engine.predict(draws, "20261205100040110", recentPredictionsNewestFirst = historyNewestFirst)
    assertEquals(3, recoveryPred.martingaleLevel)
    assertTrue(recoveryPred.factors.last().summary.contains("L3"))
  }
}
