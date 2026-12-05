package com.example.data

import com.example.data.local.DrawCacheEntity
import com.example.data.local.PredictionEntity
import com.example.data.local.WinGoDao
import com.example.data.network.WinGoApiService
import com.example.data.network.WinGoHistoryParser
import com.example.domain.BigSmallPredictionEngine
import com.example.model.BigSmall
import com.example.model.DrawResult
import com.example.model.PredictionOutcome
import com.example.model.SyncPhase
import com.example.model.WinGoLiveState
import java.util.concurrent.atomic.AtomicInteger
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock

class WinGoSyncRepository(
  private val apiService: WinGoApiService,
  private val dao: WinGoDao,
  private val predictionEngine: BigSmallPredictionEngine = BigSmallPredictionEngine(),
) {
  private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
  private val fetchMutex = Mutex()
  private val activeConsumers = AtomicInteger(0)

  private val _liveState = MutableStateFlow(WinGoLiveState())
  val liveState: StateFlow<WinGoLiveState> = _liveState.asStateFlow()

  private var syncTickerJob: Job? = null
  private var lastKnownIssueNumber: String? = null
  private var lastSyncedMinuteSlot: Long = -1L
  private var lastFetchAttemptMs: Long = 0L
  private var consecutiveFailures: Int = 0
  private var serverClockOffsetMs: Long = 0L

  init {
    observeLocalStorage()
  }

  private fun observeLocalStorage() {
    scope.launch {
      dao.observePredictionHistory(limit = 60).collect { entities ->
        val items = entities.map { it.toDomain() }
        val stats = com.example.model.ParoliCycleStats.fromHistoryNewestFirst(items)
        _liveState.update { it.copy(predictionHistory = items, paroliStats = stats) }
      }
    }
    scope.launch {
      dao.observeRecentDraws(limit = 30).collect { entities ->
        val draws =
          entities
            .map { it.toDomain() }
            .sortedWith { a, b ->
              WinGoHistoryParser.compareIssueNumbersDesc(a.issueNumber, b.issueNumber)
            }
        if (draws.isNotEmpty() && lastKnownIssueNumber == null) {
          lastKnownIssueNumber = draws.first().issueNumber
        }
        _liveState.update { it.copy(recentDraws = draws) }
      }
    }
  }

  fun setOverlayActive(active: Boolean) {
    _liveState.update { it.copy(isOverlayActive = active) }
  }

  fun acquireLiveSync() {
    val count = activeConsumers.incrementAndGet()
    if (count == 1) {
      startSyncLoop()
    } else if (_liveState.value.currentPrediction == null) {
      scope.launch { refreshNow(force = false) }
    }
  }

  fun releaseLiveSync() {
    val remaining = activeConsumers.decrementAndGet().coerceAtLeast(0)
    if (remaining == 0) {
      activeConsumers.set(0)
      syncTickerJob?.cancel()
      syncTickerJob = null
    }
  }

  fun requestManualRefresh() {
    scope.launch { refreshNow(force = true) }
  }

  fun clearPredictionHistory() {
    scope.launch { dao.clearPredictionHistory() }
  }

  private fun startSyncLoop() {
    syncTickerJob?.cancel()
    syncTickerJob =
      scope.launch {
        // Immediate initial fetch on start
        refreshNow(force = true)

        while (isActive) {
          val nowMs = System.currentTimeMillis()
          val syncedNowMs = nowMs + serverClockOffsetMs
          val currentMinuteSlot = syncedNowMs / 60_000L
          val secondInMinute = ((syncedNowMs / 1000L) % 60L).toInt()
          val remaining = (60 - secondInMinute).coerceIn(1, 60)

          _liveState.update { state ->
            if (state.secondsRemaining != remaining) {
              state.copy(secondsRemaining = remaining)
            } else {
              state
            }
          }

          val awaitingNewMinuteDraw = currentMinuteSlot > lastSyncedMinuteSlot
          val elapsedSinceFetch = nowMs - lastFetchAttemptMs

          when {
            // Round just rolled over -> poll rapidly right after :00 until the new issue arrives!
            awaitingNewMinuteDraw && secondInMinute >= 1 && elapsedSinceFetch >= 2_200L -> {
              _liveState.update {
                if (it.syncPhase == SyncPhase.LIVE) it.copy(syncPhase = SyncPhase.SETTLING) else it
              }
              refreshNow(force = false)
            }
            // Retry with gentle backoff when reconnecting
            consecutiveFailures > 0 -> {
              val backoffMs = (3_000L * (1 shl consecutiveFailures.coerceAtMost(2))).coerceAtMost(12_000L)
              if (elapsedSinceFetch >= backoffMs) {
                refreshNow(force = false)
              }
            }
            // Periodic sanity check mid-round in case initial cache was stale
            _liveState.value.currentPrediction == null && elapsedSinceFetch >= 4_000L -> {
              refreshNow(force = false)
            }
          }

          delay(500L)
        }
      }
  }

  suspend fun refreshNow(force: Boolean = false) {
    fetchMutex.withLock {
      val nowMs = System.currentTimeMillis()
      if (!force && nowMs - lastFetchAttemptMs < 1_500L) return
      lastFetchAttemptMs = nowMs

      try {
        val response = apiService.fetchHistoryIssuePage(timestampMs = nowMs)
        if (!response.isSuccessful) {
          handleFetchError("API HTTP ${response.code()}")
          return
        }

        val rawBody = response.body()?.string().orEmpty()
        val headerDateMs = response.headers().getDate("Date")?.time
        val parsed = WinGoHistoryParser.parse(rawBody, headerDateMs)

        if (parsed.draws.isEmpty()) {
          handleFetchError("Empty history response")
          return
        }

        // Synchronize local clock offset with server time for tight 1-minute rollover accuracy
        parsed.serverTimeMs?.let { srvMs ->
          val measuredOffset = srvMs - System.currentTimeMillis()
          // Smoothly accept realistic offsets (within +/- 5 minutes) to prevent erratic jumps
          if (kotlin.math.abs(measuredOffset) <= 300_000L) {
            serverClockOffsetMs = measuredOffset
          }
        }

        val fetchedAtMs = System.currentTimeMillis()
        dao.upsertDraws(
          parsed.draws.map { draw ->
            DrawCacheEntity(
              issueNumber = draw.issueNumber,
              digit = draw.digit,
              rawColor = draw.rawColor,
              fetchedAtMs = fetchedAtMs,
            )
          }
        )
        dao.pruneOldDraws()

        // Pull full cached window (up to 200 recent draws) for deeper trend & Markov analysis
        val fullWindow =
          dao.getRecentDraws(limit = 200)
            .map { it.toDomain() }
            .sortedWith { a, b ->
              WinGoHistoryParser.compareIssueNumbersDesc(a.issueNumber, b.issueNumber)
            }

        val latestDraw = fullWindow.firstOrNull() ?: parsed.draws.first()
        val isNewIssue = lastKnownIssueNumber != latestDraw.issueNumber

        // Settle any pending predictions whose period now appears in the draw history
        settlePendingPredictions(fullWindow, fetchedAtMs)

        val upcomingPeriod = WinGoHistoryParser.nextIssueNumber(latestDraw.issueNumber)
        val updatedHistory =
          dao.getPredictionHistorySnapshot(limit = 60).map { it.toDomain() }
        val currentParoliStats =
          com.example.model.ParoliCycleStats.fromHistoryNewestFirst(updatedHistory)

        // Keep prediction locked for the active period if already recorded in Room
        val existingForUpcoming = dao.getPredictionByPeriod(upcomingPeriod)
        val computedPrediction =
          predictionEngine.predict(
            drawsNewestFirst = fullWindow,
            upcomingPeriod = upcomingPeriod,
            nowMs = fetchedAtMs,
            recentPredictionsNewestFirst = updatedHistory,
          )

        val activePrediction =
          if (existingForUpcoming != null) {
            val lockedSide = BigSmall.fromNameOrNull(existingForUpcoming.predicted) ?: computedPrediction.prediction
            computedPrediction.copy(
              prediction = lockedSide,
              accuracyPercent = existingForUpcoming.accuracyPercent,
              generatedAtMs = existingForUpcoming.createdAtMs,
            )
          } else {
            dao.insertPredictionIfAbsent(
              PredictionEntity(
                periodNumber = upcomingPeriod,
                predicted = computedPrediction.prediction.name,
                accuracyPercent = computedPrediction.accuracyPercent,
                outcome = PredictionOutcome.PENDING.name,
                createdAtMs = fetchedAtMs,
              )
            )
            computedPrediction
          }

        val syncedNowMs = System.currentTimeMillis() + serverClockOffsetMs
        val minuteSlot = syncedNowMs / 60_000L
        val secondInMinute = ((syncedNowMs / 1000L) % 60L).toInt()

        if (isNewIssue || lastSyncedMinuteSlot == -1L || secondInMinute >= 15) {
          lastSyncedMinuteSlot = minuteSlot
        }
        lastKnownIssueNumber = latestDraw.issueNumber
        consecutiveFailures = 0

        val refreshedHistory =
          dao.getPredictionHistorySnapshot(limit = 60).map { it.toDomain() }
        val finalParoliStats =
          com.example.model.ParoliCycleStats.fromHistoryNewestFirst(refreshedHistory)

        _liveState.update { state ->
          state.copy(
            currentPrediction = activePrediction,
            recentDraws = fullWindow.take(30),
            predictionHistory = refreshedHistory,
            paroliStats = finalParoliStats,
            secondsRemaining = (60 - secondInMinute).coerceIn(1, 60),
            syncPhase = SyncPhase.LIVE,
            lastUpdatedMs = fetchedAtMs,
            serverClockOffsetMs = serverClockOffsetMs,
            errorMessage = null,
          )
        }
      } catch (e: Exception) {
        handleFetchError(e.localizedMessage ?: "Network unavailable")
      }
    }
  }

  private suspend fun settlePendingPredictions(draws: List<DrawResult>, settledAtMs: Long) {
    val drawMap = draws.associateBy { it.issueNumber }
    val pendingList = dao.getPendingPredictions()
    for (pending in pendingList) {
      val actual = drawMap[pending.periodNumber] ?: continue
      val predictedSize = BigSmall.fromNameOrNull(pending.predicted) ?: continue
      val outcome =
        if (predictedSize == actual.size) PredictionOutcome.WIN else PredictionOutcome.LOSE
      dao.settlePrediction(
        periodNumber = pending.periodNumber,
        actualDigit = actual.digit,
        actualSize = actual.size.name,
        outcome = outcome.name,
        settledAtMs = settledAtMs,
      )
    }
  }

  private suspend fun handleFetchError(message: String) {
    consecutiveFailures++
    // If we have locally cached draws and no current prediction yet, compute from cache
    if (_liveState.value.currentPrediction == null) {
      val cached =
        dao.getRecentDraws(limit = 200)
          .map { it.toDomain() }
          .sortedWith { a, b ->
            WinGoHistoryParser.compareIssueNumbersDesc(a.issueNumber, b.issueNumber)
          }
      if (cached.isNotEmpty()) {
        val upcoming = WinGoHistoryParser.nextIssueNumber(cached.first().issueNumber)
        val fallbackPred =
          predictionEngine.predict(
            drawsNewestFirst = cached,
            upcomingPeriod = upcoming,
            recentPredictionsNewestFirst = _liveState.value.predictionHistory,
          )
        _liveState.update {
          it.copy(
            currentPrediction = fallbackPred,
            recentDraws = cached.take(30),
          )
        }
      }
    }

    _liveState.update { state ->
      state.copy(
        syncPhase = SyncPhase.RECONNECTING,
        errorMessage = message,
      )
    }
  }
}
