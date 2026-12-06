package com.example.data

import com.example.data.local.DrawCacheEntity
import com.example.data.local.HudPreferences
import com.example.data.local.PredictionEntity
import com.example.data.local.WinGoDao
import com.example.data.network.WinGoApiService
import com.example.data.network.WinGoHistoryParser
import com.example.domain.BigSmallPredictionEngine
import com.example.model.BigSmall
import com.example.model.DrawResult
import com.example.model.ParoliCycleStats
import com.example.model.PredictionOutcome
import com.example.model.SyncPhase
import com.example.model.WinGoLiveState
import com.example.util.SureshotSoundPlayer
import java.util.concurrent.atomic.AtomicInteger
import kotlin.math.abs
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
  private val hudPreferences: HudPreferences? = null,
  private val predictionEngine: BigSmallPredictionEngine = BigSmallPredictionEngine(),
  private val soundPlayer: SureshotSoundPlayer = SureshotSoundPlayer(),
) {
  private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
  private val fetchMutex = Mutex()
  private val activeConsumers = AtomicInteger(0)

  private val _liveState = MutableStateFlow(WinGoLiveState())
  val liveState: StateFlow<WinGoLiveState> = _liveState.asStateFlow()

  private var syncTickerJob: Job? = null
  private var lastKnownIssueNumber: String? = null
  private var lastAlertedSureshotPeriod: String? = null
  private var lastSyncedMinuteSlot: Long = -1L
  private var lastFetchAttemptMs: Long = 0L
  private var consecutiveFailures: Int = 0
  private var serverClockOffsetMs: Long = 0L
  @Volatile private var sureshotSoundEnabled: Boolean = true

  init {
    observeLocalStorage()
  }

  private fun observeLocalStorage() {
    scope.launch {
      hudPreferences?.let { prefs ->
        val (savedWeights, savedGen) = prefs.loadMlState(BigSmallPredictionEngine.ML_FEATURE_DIM)
        predictionEngine.loadPersistedMlState(savedWeights, savedGen)
      }
    }
    scope.launch {
      hudPreferences?.sureshotSoundEnabled?.collect { enabled ->
        sureshotSoundEnabled = enabled
        _liveState.update { it.copy(sureshotSoundEnabled = enabled) }
      }
    }
    scope.launch {
      dao.observePredictionHistory(limit = 60).collect { entities ->
        val items = entities.map { it.toDomain() }
        val stats = ParoliCycleStats.fromHistoryNewestFirst(items)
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
            awaitingNewMinuteDraw && secondInMinute >= 1 && elapsedSinceFetch >= 2_200L -> {
              _liveState.update {
                if (it.syncPhase == SyncPhase.LIVE) it.copy(syncPhase = SyncPhase.SETTLING) else it
              }
              refreshNow(force = false)
            }
            consecutiveFailures > 0 -> {
              val backoffMs = (3_000L * (1 shl consecutiveFailures.coerceAtMost(2))).coerceAtMost(12_000L)
              if (elapsedSinceFetch >= backoffMs) {
                refreshNow(force = false)
              }
            }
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

        parsed.serverTimeMs?.let { srvMs ->
          val measuredOffset = srvMs - System.currentTimeMillis()
          if (abs(measuredOffset) <= 300_000L) {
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

        val fullWindow =
          dao.getRecentDraws(limit = 200)
            .map { it.toDomain() }
            .sortedWith { a, b ->
              WinGoHistoryParser.compareIssueNumbersDesc(a.issueNumber, b.issueNumber)
            }

        val latestDraw = fullWindow.firstOrNull() ?: parsed.draws.first()
        val isNewIssue = lastKnownIssueNumber != latestDraw.issueNumber

        // Settle any pending Sureshot predictions whose period now appears in the draw history
        settlePendingPredictions(fullWindow, fetchedAtMs)

        // When a new draw closes, perform an online SGD update on the ML model and persist weights
        if (isNewIssue && fullWindow.size >= 8) {
          val (updatedWeights, newGen) = predictionEngine.updateOnlineMlFromSettledDraw(fullWindow)
          hudPreferences?.saveMlState(updatedWeights, newGen)
        }

        val upcomingPeriod = WinGoHistoryParser.nextIssueNumber(latestDraw.issueNumber)
        val updatedHistory =
          dao.getPredictionHistorySnapshot(limit = 60).map { it.toDomain() }

        // Check if this upcoming period was already recorded as a Sureshot earlier in this minute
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
            val lockedNumbers =
              existingForUpcoming.predictedNumbersCsv
                .split(",")
                .mapNotNull { it.trim().toIntOrNull() }
                .ifEmpty { computedPrediction.predictedNumbers }
            computedPrediction.copy(
              isSureshot = true,
              skipReason = null,
              prediction = lockedSide,
              predictedNumbers = lockedNumbers,
              accuracyPercent = existingForUpcoming.accuracyPercent,
              generatedAtMs = existingForUpcoming.createdAtMs,
            )
          } else if (computedPrediction.isSureshot) {
            // SURESHOT ONLY: Record in history and trigger Sureshot sound chime once per period!
            dao.insertPredictionIfAbsent(
              PredictionEntity(
                periodNumber = upcomingPeriod,
                predicted = computedPrediction.prediction.name,
                predictedNumbersCsv = computedPrediction.predictedNumbers.joinToString(","),
                accuracyPercent = computedPrediction.accuracyPercent,
                outcome = PredictionOutcome.PENDING.name,
                createdAtMs = fetchedAtMs,
              )
            )
            if (lastAlertedSureshotPeriod != upcomingPeriod) {
              lastAlertedSureshotPeriod = upcomingPeriod
              if (sureshotSoundEnabled) {
                soundPlayer.playSureshotChime()
              }
            }
            computedPrediction
          } else {
            // SKIP ROUND: Do NOT record in prediction_history and do NOT play chime!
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
          ParoliCycleStats.fromHistoryNewestFirst(refreshedHistory)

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
