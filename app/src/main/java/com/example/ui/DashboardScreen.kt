package com.example.ui

import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawing
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.DeleteOutline
import androidx.compose.material.icons.rounded.History
import androidx.compose.material.icons.rounded.Refresh
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.window.Dialog
import com.example.R
import com.example.model.SyncPhase
import com.example.model.WinGoLiveState
import com.example.overlay.FloatingHudRoot
import com.example.ui.theme.LivePulseTeal
import com.example.ui.theme.LoseCoral
import com.example.ui.theme.MonoFontFamily
import com.example.ui.theme.ObsidianBg
import com.example.ui.theme.ObsidianOutline
import com.example.ui.theme.ObsidianSurface
import com.example.ui.theme.SmallCyan
import com.example.ui.theme.TextMuted
import com.example.ui.theme.TextPrimary
import com.example.ui.theme.TextSecondary
import com.example.ui.theme.WarningGold
import com.example.ui.theme.WinEmerald

@Composable
fun WinGoDashboardScreen(
  state: WinGoLiveState,
  hudOpacity: Float,
  sureshotSoundEnabled: Boolean,
  hasOverlayPermission: Boolean,
  onGrantOverlayPermission: () -> Unit,
  onToggleOverlay: () -> Unit,
  onOpacityChange: (Float) -> Unit,
  onToggleSureshotSound: (Boolean) -> Unit,
  onRefreshFeed: () -> Unit,
  onClearHistory: () -> Unit,
) {
  var showHudPreviewDialog by remember { mutableStateOf(false) }

  Scaffold(
    containerColor = ObsidianBg,
    contentWindowInsets = WindowInsets.safeDrawing,
    topBar = {
      DashboardTopBar(
        syncPhase = state.syncPhase,
        onRefreshFeed = onRefreshFeed,
      )
    },
  ) { innerPadding ->
    Box(
      modifier = Modifier.fillMaxSize().padding(innerPadding),
      contentAlignment = Alignment.TopCenter,
    ) {
      LazyColumn(
        modifier = Modifier.fillMaxSize().widthIn(max = 600.dp),
        contentPadding = PaddingValues(horizontal = 16.dp, vertical = 12.dp),
        verticalArrangement = Arrangement.spacedBy(16.dp),
      ) {
        item(key = "hero_prediction") {
          LivePredictionHeroCard(
            state = state,
            onRetry = onRefreshFeed,
          )
        }

        item(key = "paroli_cycle") {
          ParoliCycleCard(stats = state.paroliStats)
        }

        item(key = "overlay_controls") {
          OverlayControlCard(
            hasOverlayPermission = hasOverlayPermission,
            isOverlayActive = state.isOverlayActive,
            hudOpacity = hudOpacity,
            sureshotSoundEnabled = sureshotSoundEnabled,
            onGrantOverlayPermission = onGrantOverlayPermission,
            onToggleOverlay = onToggleOverlay,
            onOpacityChange = onOpacityChange,
            onToggleSureshotSound = onToggleSureshotSound,
            onOpenPreview = { showHudPreviewDialog = true },
          )
        }

        item(key = "recent_draws") {
          RecentDrawsStrip(draws = state.recentDraws)
        }

        item(key = "history_header") {
          Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween,
          ) {
            Row(
              verticalAlignment = Alignment.CenterVertically,
              horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
              Text(
                text = stringResource(R.string.section_prediction_history),
                style = MaterialTheme.typography.titleSmall,
                color = TextPrimary,
              )
              if (state.totalSettled > 0) {
                val rate = state.winRatePercent ?: 0
                val losses = state.totalSettled - state.totalWins
                val rateColor = if (rate >= 50) WinEmerald else LoseCoral
                Box(
                  modifier =
                    Modifier
                      .clip(RoundedCornerShape(6.dp))
                      .background(rateColor.copy(alpha = 0.14f))
                      .border(0.75.dp, rateColor.copy(alpha = 0.45f), RoundedCornerShape(6.dp))
                      .padding(horizontal = 7.dp, vertical = 2.dp),
                ) {
                  Text(
                    text = "$rate% · ${state.totalWins}W/${losses}L",
                    style = MaterialTheme.typography.labelSmall.copy(
                      fontFamily = MonoFontFamily,
                      fontWeight = FontWeight.Bold,
                    ),
                    color = rateColor,
                  )
                }
              }
            }

            if (state.predictionHistory.isNotEmpty()) {
              Row(
                modifier =
                  Modifier
                    .clip(RoundedCornerShape(8.dp))
                    .clickable(onClick = onClearHistory)
                    .padding(horizontal = 8.dp, vertical = 6.dp)
                    .testTag("clear_history_button"),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(4.dp),
              ) {
                Icon(
                  imageVector = Icons.Rounded.DeleteOutline,
                  contentDescription = stringResource(R.string.cd_clear_history),
                  tint = TextMuted,
                  modifier = Modifier.size(16.dp),
                )
                Text(
                  text = stringResource(R.string.btn_clear_history),
                  style = MaterialTheme.typography.labelSmall,
                  color = TextMuted,
                )
              }
            }
          }
        }

        if (state.predictionHistory.isEmpty()) {
          item(key = "history_empty") {
            EmptyHistoryPlaceholder()
          }
        } else {
          items(state.predictionHistory, key = { it.periodNumber }) { item ->
            PredictionHistoryCardRow(
              item = item,
              paroliStepLabel = state.paroliStats.stepLabelsByPeriod[item.periodNumber],
              isCompletedParoliCycleWin = item.periodNumber in state.paroliStats.cycleWinPeriods,
            )
          }
        }

        item(key = "disclaimer") {
          Text(
            text = stringResource(R.string.disclaimer_statistical),
            style = MaterialTheme.typography.bodySmall.copy(fontSize = 11.sp),
            color = TextMuted,
            textAlign = TextAlign.Center,
            modifier = Modifier.fillMaxWidth().padding(top = 6.dp, bottom = 16.dp),
          )
        }
      }
    }
  }

  if (showHudPreviewDialog) {
    HudPreviewDialog(
      state = state,
      hudOpacity = hudOpacity,
      onDismiss = { showHudPreviewDialog = false },
    )
  }
}

@Composable
private fun DashboardTopBar(
  syncPhase: SyncPhase,
  onRefreshFeed: () -> Unit,
) {
  val statusColor =
    when (syncPhase) {
      SyncPhase.LIVE -> LivePulseTeal
      SyncPhase.SETTLING -> WarningGold
      SyncPhase.CONNECTING -> SmallCyan
      SyncPhase.RECONNECTING -> LoseCoral
    }
  val statusText =
    when (syncPhase) {
      SyncPhase.LIVE -> stringResource(R.string.label_synced_live)
      SyncPhase.SETTLING -> stringResource(R.string.label_awaiting_result)
      SyncPhase.CONNECTING -> stringResource(R.string.label_syncing)
      SyncPhase.RECONNECTING -> stringResource(R.string.label_offline_retry)
    }

  Row(
    modifier =
      Modifier
        .fillMaxWidth()
        .background(ObsidianBg)
        .padding(horizontal = 16.dp, vertical = 12.dp),
    verticalAlignment = Alignment.CenterVertically,
    horizontalArrangement = Arrangement.SpaceBetween,
  ) {
    Row(
      verticalAlignment = Alignment.CenterVertically,
      horizontalArrangement = Arrangement.spacedBy(10.dp),
    ) {
      Image(
        painter = painterResource(id = R.drawable.wingo_pulse_icon_1796487917297),
        contentDescription = stringResource(R.string.cd_app_emblem),
        contentScale = ContentScale.Crop,
        modifier =
          Modifier
            .size(38.dp)
            .clip(RoundedCornerShape(10.dp))
            .border(1.dp, ObsidianOutline, RoundedCornerShape(10.dp)),
      )
      Column {
        Text(
          text = stringResource(R.string.app_name),
          style = MaterialTheme.typography.titleMedium.copy(fontWeight = FontWeight.Bold),
          color = TextPrimary,
        )
        Row(
          verticalAlignment = Alignment.CenterVertically,
          horizontalArrangement = Arrangement.spacedBy(5.dp),
        ) {
          Box(modifier = Modifier.size(6.dp).clip(CircleShape).background(statusColor))
          Text(
            text = statusText,
            style = MaterialTheme.typography.labelSmall.copy(fontSize = 10.sp),
            color = statusColor,
          )
        }
      }
    }

    IconButton(
      onClick = onRefreshFeed,
      modifier = Modifier.size(48.dp).testTag("refresh_feed_button"),
    ) {
      Icon(
        imageVector = Icons.Rounded.Refresh,
        contentDescription = stringResource(R.string.cd_refresh_feed),
        tint = TextPrimary,
      )
    }
  }
}

@Composable
private fun EmptyHistoryPlaceholder() {
  Column(
    modifier =
      Modifier
        .fillMaxWidth()
        .clip(RoundedCornerShape(16.dp))
        .background(ObsidianSurface)
        .border(1.dp, ObsidianOutline, RoundedCornerShape(16.dp))
        .padding(horizontal = 20.dp, vertical = 26.dp),
    horizontalAlignment = Alignment.CenterHorizontally,
  ) {
    Icon(
      imageVector = Icons.Rounded.History,
      contentDescription = null,
      tint = TextMuted,
      modifier = Modifier.size(32.dp),
    )
    Spacer(modifier = Modifier.height(8.dp))
    Text(
      text = stringResource(R.string.empty_history_title),
      style = MaterialTheme.typography.titleSmall,
      color = TextPrimary,
    )
    Spacer(modifier = Modifier.height(4.dp))
    Text(
      text = stringResource(R.string.empty_history_subtitle),
      style = MaterialTheme.typography.bodySmall,
      color = TextSecondary,
      textAlign = TextAlign.Center,
    )
  }
}

@Composable
private fun HudPreviewDialog(
  state: WinGoLiveState,
  hudOpacity: Float,
  onDismiss: () -> Unit,
) {
  var previewExpanded by remember { mutableStateOf(true) }

  Dialog(onDismissRequest = onDismiss) {
    Column(
      modifier =
        Modifier
          .clip(RoundedCornerShape(22.dp))
          .background(
            Brush.verticalGradient(
              colors = listOf(Color(0xFF1D3557), Color(0xFF2B2D42), Color(0xFF1A1E2B)),
            )
          )
          .border(1.dp, ObsidianOutline, RoundedCornerShape(22.dp))
          .padding(18.dp),
      horizontalAlignment = Alignment.CenterHorizontally,
    ) {
      Text(
        text = "Semi-Transparent HUD Preview",
        style = MaterialTheme.typography.labelLarge,
        color = TextPrimary,
      )
      Spacer(modifier = Modifier.height(4.dp))
      Text(
        text = "Tap minimize to test the floating bubble icon",
        style = MaterialTheme.typography.bodySmall,
        color = TextSecondary,
        textAlign = TextAlign.Center,
      )
      Spacer(modifier = Modifier.height(16.dp))

      FloatingHudRoot(
        state = state,
        isExpanded = previewExpanded,
        hudOpacity = hudOpacity,
        onExpand = { previewExpanded = true },
        onCollapse = { previewExpanded = false },
        onClose = onDismiss,
        onDragDelta = { _, _ -> },
      )
    }
  }
}
