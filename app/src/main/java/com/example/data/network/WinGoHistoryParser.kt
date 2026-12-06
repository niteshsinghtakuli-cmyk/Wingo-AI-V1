package com.example.data.network

import com.example.model.BigSmall
import com.example.model.DrawResult
import com.squareup.moshi.Moshi
import java.math.BigInteger

data class ParsedHistoryPayload(
  val draws: List<DrawResult>,
  val serverTimeMs: Long?,
)

object WinGoHistoryParser {

  private val moshi = Moshi.Builder().build()
  private val anyAdapter = moshi.adapter(Any::class.java)

  fun parse(rawJson: String, headerDateMs: Long? = null): ParsedHistoryPayload {
    val trimmed = rawJson.trim()
    if (trimmed.isEmpty()) {
      return ParsedHistoryPayload(emptyList(), headerDateMs)
    }

    val decoded = runCatching { anyAdapter.fromJson(trimmed) }.getOrNull()
      ?: return ParsedHistoryPayload(emptyList(), headerDateMs)

    var bodyServerTimeMs: Long? = null
    val rawList: List<*>? =
      when (decoded) {
        is List<*> -> decoded
        is Map<*, *> -> {
          bodyServerTimeMs = extractServerTime(decoded)
          extractDrawList(decoded)
        }
        else -> null
      }

    if (rawList == null) {
      return ParsedHistoryPayload(emptyList(), bodyServerTimeMs ?: headerDateMs)
    }

    val seen = LinkedHashMap<String, DrawResult>()
    for (entry in rawList) {
      val item = entry as? Map<*, *> ?: continue
      val draw = parseSingleItem(item) ?: continue
      seen.putIfAbsent(draw.issueNumber, draw)
    }

    val sorted =
      seen.values.sortedWith { a, b ->
        compareIssueNumbersDesc(a.issueNumber, b.issueNumber)
      }

    return ParsedHistoryPayload(
      draws = sorted,
      serverTimeMs = bodyServerTimeMs ?: headerDateMs,
    )
  }

  fun nextIssueNumber(latestIssueNumber: String): String {
    val cleaned = latestIssueNumber.trim()
    val numeric = cleaned.toBigIntegerOrNull()
    if (numeric != null) {
      val next = numeric.add(BigInteger.ONE).toString()
      return if (next.length < cleaned.length) {
        next.padStart(cleaned.length, '0')
      } else {
        next
      }
    }
    return cleaned
  }

  fun compareIssueNumbersDesc(a: String, b: String): Int {
    val aNum = a.toBigIntegerOrNull()
    val bNum = b.toBigIntegerOrNull()
    return if (aNum != null && bNum != null) {
      bNum.compareTo(aNum)
    } else {
      b.compareTo(a)
    }
  }

  /**
   * Filters a newest-first sorted list of draws so that only the current contiguous live session
   * is kept. If there is a gap larger than [maxAllowedGap] issues (e.g. from when the app was closed
   * for 15 minutes or 2 hours), all stale draws prior to the gap are dropped.
   */
  fun filterContiguousSession(
    drawsNewestFirst: List<DrawResult>,
    maxAllowedGap: Long = 2L,
  ): List<DrawResult> {
    if (drawsNewestFirst.size <= 1) return drawsNewestFirst
    val contiguous = ArrayList<DrawResult>(drawsNewestFirst.size)
    contiguous.add(drawsNewestFirst[0])
    var prevNum = drawsNewestFirst[0].issueNumber.trim().toBigIntegerOrNull() ?: return drawsNewestFirst

    for (i in 1 until drawsNewestFirst.size) {
      val candidate = drawsNewestFirst[i]
      val currNum = candidate.issueNumber.trim().toBigIntegerOrNull() ?: break
      val diff = prevNum.subtract(currNum).toLong()
      if (diff in 1L..maxAllowedGap) {
        contiguous.add(candidate)
        prevNum = currNum
      } else if (diff <= 0L) {
        continue
      } else {
        // Session gap detected (> maxAllowedGap minutes missed) — stop before stale session data!
        break
      }
    }
    return contiguous
  }

  private fun extractDrawList(root: Map<*, *>): List<*>? {
    val dataObj = root["data"] as? Map<*, *>
    if (dataObj != null) {
      (dataObj["list"] as? List<*>)?.let { return it }
      (dataObj["records"] as? List<*>)?.let { return it }
      (dataObj["items"] as? List<*>)?.let { return it }
    }
    (root["data"] as? List<*>)?.let { return it }
    (root["list"] as? List<*>)?.let { return it }
    (root["records"] as? List<*>)?.let { return it }
    return null
  }

  private fun extractServerTime(root: Map<*, *>): Long? {
    val dataObj = root["data"] as? Map<*, *>
    val candidates =
      listOf(
        root["serviceTime"],
        root["serverTime"],
        root["timestamp"],
        dataObj?.get("serviceTime"),
        dataObj?.get("serverTime"),
      )
    for (candidate in candidates) {
      val parsed = parseTimestampMillis(candidate)
      if (parsed != null && parsed > 1_600_000_000_000L) {
        return parsed
      }
    }
    return null
  }

  private fun parseTimestampMillis(raw: Any?): Long? {
    val numeric =
      when (raw) {
        is Number -> raw.toLong()
        is String -> raw.trim().toLongOrNull()
        else -> null
      } ?: return null

    return when {
      numeric in 1_600_000_000L..9_999_999_999L -> numeric * 1000L
      numeric >= 1_600_000_000_000L -> numeric
      else -> null
    }
  }

  private fun parseSingleItem(obj: Map<*, *>): DrawResult? {
    val issue =
      firstNonBlankString(
        obj["issueNumber"],
        obj["issue"],
        obj["period"],
        obj["periodId"],
      ) ?: return null

    val digit =
      parseDigit(
        obj["number"]
          ?: obj["openNum"]
          ?: obj["result"]
          ?: obj["digit"]
      ) ?: return null

    val color =
      firstNonBlankString(
        obj["color"],
        obj["colour"],
      )

    return DrawResult(
      issueNumber = issue,
      digit = digit,
      size = BigSmall.fromDigit(digit),
      rawColor = color,
    )
  }

  private fun firstNonBlankString(vararg values: Any?): String? {
    for (value in values) {
      if (value == null) continue
      val str =
        when (value) {
          is Double -> if (value % 1.0 == 0.0) value.toLong().toString() else value.toString()
          else -> value.toString().trim()
        }
      if (str.isNotEmpty() && !str.equals("null", ignoreCase = true)) {
        return str
      }
    }
    return null
  }

  private fun parseDigit(raw: Any?): Int? {
    if (raw == null) return null
    return when (raw) {
      is Number -> raw.toInt().takeIf { it in 0..9 }
      is String -> {
        val cleaned = raw.trim()
        cleaned.toIntOrNull()?.takeIf { it in 0..9 }
          ?: cleaned.firstOrNull { it.isDigit() }?.digitToIntOrNull()
      }
      else -> null
    }
  }
}
