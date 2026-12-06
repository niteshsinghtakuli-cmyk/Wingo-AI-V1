package com.example.overlay

import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.core.FastOutSlowInEasing
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.scaleIn
import androidx.compose.animation.scaleOut
import androidx.compose.animation.togetherWith
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectDragGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.Close
import androidx.compose.material.icons.rounded.DragIndicator
import androidx.compose.material.icons.rounded.Remove
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.example.R
import com.example.model.BigSmall
import com.example.model.PredictionHistoryItem
import com.example.model.PredictionOutcome
import com.example.model.SyncPhase
import com.example.model.WinGoLiveState
import com.example.ui.theme.BigAmber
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
import java.util.Locale

@Composable
fun FloatingHudRoot(
  state: WinGoLiveState,
  isExpanded: Boolean,
  hudOpacity: Float,
  onExpand: () -> Unit,
  onCollapse: () -> Unit,
  onClose: () -> Unit,
  onDragDelta: (dx: Float, dy: Float) -> Unit,
) {
  AnimatedContent(
    targetState = isExpanded,
    transitionSpec = {
      (fadeIn(tween(180)) + scaleIn(initialScale = 0.90f, animationSpec = tween(180))) togetherWith
        (fadeOut(tween(140)) + scaleOut(targetScale = 0.92f, animationSpec = tween(140)))
    },
    label = "hud_expand_transition",
  ) { expanded ->
    if (expanded) {
      ExpandedHudPanel(
        state = state,
        hudOpacity = hudOpacity,
        onCollapse = onCollapse,
        onClose = onClose,
        onDragDelta = onDragDelta,
      )
    } else {
      CollapsedHudBubble(
        state = state,
        hudOpacity = hudOpacity,
        onExpand = onExpand,
        onDragDelta = onDragDelta,
      )
    }
  }
}

@Composable
fun CollapsedHudBubble(
  state: WinGoLiveState,
  hudOpacity: Float,
  onExpand: () -> Unit,
  onDragDelta: (dx: Float, dy: Float) -> Unit,
) {
  val prediction = state.currentPrediction
  val isSureshot = prediction?.isSureshot == true
  val accentColor =
    when {
      !isSureshot -> TextMuted
      prediction?.prediction == BigSmall.BIG -> BigAmber
      prediction?.prediction == BigSmall.SMALL -> SmallCyan
      else -> LivePulseTeal
    }
  val progress = (state.secondsRemaining.coerceIn(0, 60) / 60f)
  val expandDescription = stringResource(R.string.cd_expand_hud)

  Box(
    modifier =
      Modifier
        .size(62.dp)
        .clip(CircleShape)
        .background(ObsidianBg.copy(alpha = (hudOpacity + 0.08f).coerceAtMost(0.92f)))
        .pointerInput(Unit) {
          detectDragGestures { change, dragAmount ->
            change.consume()
            onDragDelta(dragAmount.x, dragAmount.y)
          }
        }
        .clickable(onClick = onExpand)
        .semantics { contentDescription = expandDescription }
        .testTag("floating_hud_bubble"),
    contentAlignment = Alignment.Center,
  ) {
    Canvas(modifier = Modifier.size(62.dp)) {
      val strokePx = 3.dp.toPx()
      val inset = strokePx / 2f + 1.dp.toPx()
      val arcSize = Size(size.width - inset * 2f, size.height - inset * 2f)
      drawArc(
        color = ObsidianOutline.copy(alpha = 0.65f),
        startAngle = 0f,
        sweepAngle = 360f,
        useCenter = false,
        topLeft = Offset(inset, inset),
        size = arcSize,
        style = Stroke(width = strokePx, cap = StrokeCap.Round),
      )
      drawArc(
        color = accentColor,
        startAngle = -90f,
        sweepAngle = 360f * progress,
        useCenter = false,
        topLeft = Offset(inset, inset),
        size = arcSize,
        style = Stroke(width = strokePx, cap = StrokeCap.Round),
      )
    }

    Column(
      horizontalAlignment = Alignment.CenterHorizontally,
      verticalArrangement = Arrangement.Center,
    ) {
      val topLabel =
        if (!isSureshot) {
          "SKIP"
        } else {
          val nums = prediction?.predictedNumbers?.joinToString("") ?: ""
          if (nums.isNotEmpty()) "${prediction?.prediction?.shortCode}·$nums"
          else prediction?.prediction?.shortCode ?: "—"
        }
      Text(
        text = topLabel,
        style = MaterialTheme.typography.labelLarge.copy(
          fontFamily = MonoFontFamily,
          fontWeight = FontWeight.Bold,
          fontSize = if (isSureshot) 13.sp else 11.sp,
          lineHeight = 14.sp,
        ),
        color = accentColor,
      )
      Text(
        text = "${state.secondsRemaining}s",
        style = MaterialTheme.typography.labelSmall.copy(
          fontFamily = MonoFontFamily,
          fontSize = 10.sp,
          lineHeight = 11.sp,
        ),
        color = TextPrimary.copy(alpha = 0.90f),
      )
    }
  }
}

/**
 * Semi-transparent floating HUD panel displaying:
 * 1. Upcoming Period No. + Paroli Step
 * 2. SURESHOT Size Prediction + 2 Number Predictions + Accuracy % (or SKIP ROUND banner)
 * 3. History of Sureshot predictions only (Skips excluded) with WIN / LOSE / ★ 3/3 WIN / #HIT
 */
@Composable
fun ExpandedHudPanel(
  state: WinGoLiveState,
  hudOpacity: Float,
  onCollapse: () -> Unit,
  onClose: () -> Unit,
  onDragDelta: (dx: Float, dy: Float) -> Unit,
  modifier: Modifier = Modifier,
) {
  val prediction = state.currentPrediction
  val isSureshot = prediction?.isSureshot == true
  val accentColor =
    when {
      !isSureshot -> WarningGold
      prediction?.prediction == BigSmall.BIG -> BigAmber
      prediction?.prediction == BigSmall.SMALL -> SmallCyan
      else -> LivePulseTeal
    }

  val pulseTransition = rememberInfiniteTransition(label = "hud_live_pulse")
  val pulseAlpha by
    pulseTransition.animateFloat(
      initialValue = 0.35f,
      targetValue = 1.0f,
      animationSpec = infiniteRepeatable(tween(900, easing = FastOutSlowInEasing), RepeatMode.Reverse),
      label = "pulse_alpha",
    )

  val panelBg = ObsidianBg.copy(alpha = hudOpacity.coerceIn(0.45f, 0.92f))
  val innerSurface = ObsidianSurface.copy(alpha = (hudOpacity * 0.72f).coerceIn(0.32f, 0.75f))
  val shape = RoundedCornerShape(16.dp)

  Column(
    modifier =
      modifier
        .width(272.dp)
        .clip(shape)
        .background(panelBg)
        .border(1.dp, accentColor.copy(alpha = 0.45f), shape)
        .padding(horizontal = 12.dp, vertical = 10.dp)
        .testTag("floating_hud_panel"),
  ) {
    // Draggable compact top bar
    Row(
      modifier =
        Modifier
          .fillMaxWidth()
          .pointerInput(Unit) {
            detectDragGestures { change, dragAmount ->
              change.consume()
              onDragDelta(dragAmount.x, dragAmount.y)
            }
          },
      verticalAlignment = Alignment.CenterVertically,
    ) {
      Icon(
        imageVector = Icons.Rounded.DragIndicator,
        contentDescription = null,
        tint = TextMuted,
        modifier = Modifier.size(16.dp),
      )
      Spacer(modifier = Modifier.width(4.dp))
      Box(
        modifier =
          Modifier
            .size(7.dp)
            .clip(CircleShape)
            .background(
              when (state.syncPhase) {
                SyncPhase.LIVE -> LivePulseTeal.copy(alpha = pulseAlpha)
                SyncPhase.SETTLING -> WarningGold.copy(alpha = pulseAlpha)
                SyncPhase.CONNECTING -> SmallCyan.copy(alpha = pulseAlpha)
                SyncPhase.RECONNECTING -> LoseCoral.copy(alpha = pulseAlpha)
              }
            )
      )
      Spacer(modifier = Modifier.width(6.dp))
      Text(
        text = stringResource(R.string.hud_title),
        style = MaterialTheme.typography.labelLarge,
        color = TextPrimary,
      )
      Spacer(modifier = Modifier.weight(1f))

      // Synced 1-minute countdown chip
      Box(
        modifier =
          Modifier
            .clip(RoundedCornerShape(6.dp))
            .background(innerSurface)
            .border(0.75.dp, ObsidianOutline.copy(alpha = 0.7f), RoundedCornerShape(6.dp))
            .padding(horizontal = 6.dp, vertical = 2.dp),
      ) {
        Text(
          text =
            if (state.syncPhase == SyncPhase.SETTLING) {
              "SYNC"
            } else {
              String.format(Locale.US, "00:%02d", state.secondsRemaining.coerceIn(0, 59))
            },
          style = MaterialTheme.typography.labelSmall.copy(
            fontFamily = MonoFontFamily,
            fontWeight = FontWeight.Bold,
            fontSize = 11.sp,
          ),
          color = if (state.secondsRemaining <= 5) WarningGold else TextPrimary,
        )
      }

      Spacer(modifier = Modifier.width(2.dp))
      IconButton(
        onClick = onCollapse,
        modifier = Modifier.size(32.dp).testTag("hud_minimize_button"),
      ) {
        Icon(
          imageVector = Icons.Rounded.Remove,
          contentDescription = stringResource(R.string.cd_minimize_hud),
          tint = TextSecondary,
          modifier = Modifier.size(18.dp),
        )
      }
      IconButton(
        onClick = onClose,
        modifier = Modifier.size(32.dp).testTag("hud_close_button"),
      ) {
        Icon(
          imageVector = Icons.Rounded.Close,
          contentDescription = stringResource(R.string.cd_close_hud),
          tint = TextSecondary,
          modifier = Modifier.size(16.dp),
        )
      }
    }

    Spacer(modifier = Modifier.height(6.dp))

    // Upcoming Period No. + Paroli 3-Win Step Indicator
    Row(
      modifier =
        Modifier
          .fillMaxWidth()
          .clip(RoundedCornerShape(10.dp))
          .background(innerSurface)
          .padding(horizontal = 10.dp, vertical = 6.dp),
      verticalAlignment = Alignment.CenterVertically,
      horizontalArrangement = Arrangement.SpaceBetween,
    ) {
      val step = state.paroliStats.currentStep
      val mult = state.paroliStats.compoundMultiplier
      val stepColor =
        when (step) {
          1 -> SmallCyan
          2 -> BigAmber
          else -> WinEmerald
        }
      Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(5.dp)) {
        Text(
          text = stringResource(R.string.hud_period_short),
          style = MaterialTheme.typography.labelSmall,
          color = TextMuted,
        )
        Box(
          modifier =
            Modifier
              .clip(RoundedCornerShape(4.dp))
              .background(stepColor.copy(alpha = 0.18f))
              .padding(horizontal = 5.dp, vertical = 1.dp),
        ) {
          Text(
            text = "P$step/3·${mult}x",
            style = MaterialTheme.typography.labelSmall.copy(
              fontFamily = MonoFontFamily,
              fontWeight = FontWeight.Bold,
              fontSize = 9.sp,
            ),
            color = stepColor,
          )
        }
      }
      Text(
        text = prediction?.upcomingPeriod ?: "Fetching…",
        style = MaterialTheme.typography.labelLarge.copy(
          fontFamily = MonoFontFamily,
          fontWeight = FontWeight.SemiBold,
          fontSize = 12.sp,
        ),
        color = TextPrimary,
        maxLines = 1,
        overflow = TextOverflow.Ellipsis,
        modifier = Modifier.testTag("hud_period_text"),
      )
    }

    Spacer(modifier = Modifier.height(8.dp))

    // Current Round SURESHOT (Size + 2 Numbers + Accuracy) OR SKIP Banner
    if (prediction == null || isSureshot) {
      Column(
        modifier =
          Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(12.dp))
            .background(accentColor.copy(alpha = 0.14f))
            .border(1.dp, accentColor.copy(alpha = 0.48f), RoundedCornerShape(12.dp))
            .padding(horizontal = 12.dp, vertical = 10.dp),
      ) {
        Row(
          modifier = Modifier.fillMaxWidth(),
          verticalAlignment = Alignment.CenterVertically,
          horizontalArrangement = Arrangement.SpaceBetween,
        ) {
          Column(modifier = Modifier.weight(1f)) {
            Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(5.dp)) {
              Text(
                text = stringResource(R.string.label_next_prediction),
                style = MaterialTheme.typography.labelSmall,
                color = TextSecondary,
              )
              Box(
                modifier =
                  Modifier
                    .clip(RoundedCornerShape(4.dp))
                    .background(WinEmerald.copy(alpha = 0.20f))
                    .padding(horizontal = 4.dp, vertical = 1.dp),
              ) {
                Text(
                  text = "SURESHOT",
                  style = MaterialTheme.typography.labelSmall.copy(
                    fontWeight = FontWeight.Bold,
                    fontSize = 8.sp,
                  ),
                  color = WinEmerald,
                )
              }
            }
            Spacer(modifier = Modifier.height(2.dp))
            Text(
              text = prediction?.prediction?.label ?: "—",
              style = MaterialTheme.typography.headlineMedium.copy(
                fontWeight = FontWeight.Bold,
                fontSize = 25.sp,
                lineHeight = 27.sp,
              ),
              color = accentColor,
              modifier = Modifier.testTag("hud_prediction_text"),
            )
          }

          Column(horizontalAlignment = Alignment.End) {
            Text(
              text = stringResource(R.string.label_accuracy),
              style = MaterialTheme.typography.labelSmall,
              color = TextSecondary,
            )
            Spacer(modifier = Modifier.height(2.dp))
            Text(
              text = prediction?.let { "${it.accuracyPercent}%" } ?: "--%",
              style = MaterialTheme.typography.headlineSmall.copy(
                fontFamily = MonoFontFamily,
                fontWeight = FontWeight.Bold,
                fontSize = 21.sp,
              ),
              color = TextPrimary,
              modifier = Modifier.testTag("hud_accuracy_text"),
            )
            Spacer(modifier = Modifier.height(3.dp))
            AccuracyMiniBar(
              percent = prediction?.accuracyPercent ?: 0,
              accentColor = accentColor,
            )
          }
        }

        // 2-Number Predictions Row inside HUD
        if (prediction != null && prediction.predictedNumbers.isNotEmpty()) {
          Spacer(modifier = Modifier.height(8.dp))
          Row(
            modifier =
              Modifier
                .fillMaxWidth()
                .clip(RoundedCornerShape(8.dp))
                .background(ObsidianBg.copy(alpha = 0.55f))
                .padding(horizontal = 8.dp, vertical = 5.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween,
          ) {
            Text(
              text = "2 NUMBERS",
              style = MaterialTheme.typography.labelSmall.copy(fontSize = 9.sp),
              color = TextMuted,
            )
            Row(horizontalArrangement = Arrangement.spacedBy(6.dp), verticalAlignment = Alignment.CenterVertically) {
              prediction.predictedNumbers.forEach { num ->
                Box(
                  modifier =
                    Modifier
                      .clip(RoundedCornerShape(6.dp))
                      .background(accentColor.copy(alpha = 0.22f))
                      .border(0.75.dp, accentColor.copy(alpha = 0.65f), RoundedCornerShape(6.dp))
                      .padding(horizontal = 8.dp, vertical = 2.dp),
                ) {
                  Text(
                    text = "#$num",
                    style = MaterialTheme.typography.labelSmall.copy(
                      fontFamily = MonoFontFamily,
                      fontWeight = FontWeight.Bold,
                      fontSize = 11.sp,
                    ),
                    color = accentColor,
                  )
                }
              }
              Text(
                text = "${prediction.numberAccuracyPercent}%",
                style = MaterialTheme.typography.labelSmall.copy(
                  fontFamily = MonoFontFamily,
                  fontSize = 10.sp,
                ),
                color = TextSecondary,
              )
            }
          }
        }
      }
    } else {
      // SKIP ROUND Banner
      Column(
        modifier =
          Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(12.dp))
            .background(WarningGold.copy(alpha = 0.12f))
            .border(1.dp, WarningGold.copy(alpha = 0.45f), RoundedCornerShape(12.dp))
            .padding(horizontal = 12.dp, vertical = 10.dp),
      ) {
        Row(
          modifier = Modifier.fillMaxWidth(),
          verticalAlignment = Alignment.CenterVertically,
          horizontalArrangement = Arrangement.SpaceBetween,
        ) {
          Text(
            text = stringResource(R.string.label_skip_round),
            style = MaterialTheme.typography.titleMedium.copy(
              fontWeight = FontWeight.Bold,
              fontSize = 20.sp,
            ),
            color = WarningGold,
            modifier = Modifier.testTag("hud_prediction_text"),
          )
          Box(
            modifier =
              Modifier
                .clip(RoundedCornerShape(5.dp))
                .background(ObsidianBg.copy(alpha = 0.6f))
                .padding(horizontal = 6.dp, vertical = 2.dp),
          ) {
            Text(
              text = stringResource(R.string.label_wait_sureshot),
              style = MaterialTheme.typography.labelSmall.copy(fontSize = 9.sp),
              color = TextSecondary,
            )
          }
        }
        Spacer(modifier = Modifier.height(3.dp))
        Text(
          text = prediction.skipReason ?: "Low confidence — waiting for next Sureshot",
          style = MaterialTheme.typography.bodySmall.copy(fontSize = 10.sp),
          color = TextSecondary,
          maxLines = 1,
          overflow = TextOverflow.Ellipsis,
        )
      }
    }

    Spacer(modifier = Modifier.height(9.dp))
    HorizontalDivider(color = ObsidianOutline.copy(alpha = 0.55f), thickness = 0.75.dp)
    Spacer(modifier = Modifier.height(7.dp))

    // History section header (Sureshots only, Skips excluded)
    Row(
      modifier = Modifier.fillMaxWidth(),
      verticalAlignment = Alignment.CenterVertically,
      horizontalArrangement = Arrangement.SpaceBetween,
    ) {
      Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(5.dp)) {
        Text(
          text = stringResource(R.string.hud_history_header),
          style = MaterialTheme.typography.labelSmall,
          color = TextMuted,
        )
        Row(horizontalArrangement = Arrangement.spacedBy(3.dp)) {
          for (dot in 1..3) {
            val dotFilled = dot <= state.paroliStats.currentWinChain
            Box(
              modifier =
                Modifier
                  .size(6.dp)
                  .clip(CircleShape)
                  .background(if (dotFilled) WinEmerald else ObsidianOutline),
            )
          }
        }
      }

      if (state.totalSettled > 0) {
        Text(
          text = "3W: ${state.paroliStats.completedThreeWinCycles} · ${state.totalWins}W/${state.totalSettled - state.totalWins}L",
          style = MaterialTheme.typography.labelSmall.copy(
            fontFamily = MonoFontFamily,
            fontWeight = FontWeight.Bold,
            fontSize = 10.sp,
          ),
          color = if (state.paroliStats.completedThreeWinCycles > 0) BigAmber else WinEmerald,
        )
      }
    }

    Spacer(modifier = Modifier.height(5.dp))

    val settledHistory =
      state.predictionHistory.filter { it.outcome != PredictionOutcome.PENDING }.take(15)

    if (settledHistory.isEmpty()) {
      Box(
        modifier =
          Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(8.dp))
            .background(innerSurface)
            .padding(vertical = 10.dp, horizontal = 8.dp),
        contentAlignment = Alignment.Center,
      ) {
        Text(
          text = stringResource(R.string.hud_no_history),
          style = MaterialTheme.typography.bodySmall.copy(fontSize = 10.sp),
          color = TextMuted,
        )
      }
    } else {
      LazyColumn(
        modifier = Modifier.fillMaxWidth().heightIn(max = 128.dp).testTag("hud_history_list"),
        verticalArrangement = Arrangement.spacedBy(4.dp),
      ) {
        items(settledHistory, key = { it.periodNumber }) { item ->
          val isCycleWin = item.periodNumber in state.paroliStats.cycleWinPeriods
          HudHistoryRow(
            item = item,
            isCycleWin = isCycleWin,
            rowBg = innerSurface,
          )
        }
      }
    }
  }
}

@Composable
private fun AccuracyMiniBar(percent: Int, accentColor: Color) {
  val fillFraction = (percent.coerceIn(0, 100) / 100f)
  Box(
    modifier =
      Modifier
        .width(64.dp)
        .height(4.dp)
        .clip(CircleShape)
        .background(ObsidianOutline.copy(alpha = 0.65f)),
  ) {
    Box(
      modifier =
        Modifier
          .fillMaxWidth(fillFraction)
          .height(4.dp)
          .clip(CircleShape)
          .background(accentColor),
    )
  }
}

@Composable
private fun HudHistoryRow(
  item: PredictionHistoryItem,
  isCycleWin: Boolean,
  rowBg: Color,
) {
  val predColor = if (item.predicted == BigSmall.BIG) BigAmber else SmallCyan
  val outcomeColor =
    when {
      isCycleWin -> BigAmber
      item.outcome == PredictionOutcome.WIN -> WinEmerald
      item.outcome == PredictionOutcome.LOSE -> LoseCoral
      else -> TextMuted
    }
  val outcomeLabel =
    when {
      isCycleWin && item.isNumberHit -> "★3/3+NUM"
      isCycleWin -> "★ 3/3 WIN"
      item.isNumberHit -> "WIN+NUM"
      item.outcome == PredictionOutcome.WIN -> stringResource(R.string.label_win)
      item.outcome == PredictionOutcome.LOSE -> stringResource(R.string.label_lose)
      else -> stringResource(R.string.label_pending)
    }

  Row(
    modifier =
      Modifier
        .fillMaxWidth()
        .clip(RoundedCornerShape(8.dp))
        .background(rowBg)
        .border(
          width = if (isCycleWin || item.isNumberHit) 0.75.dp else 0.dp,
          color =
            when {
              isCycleWin -> BigAmber.copy(alpha = 0.55f)
              item.isNumberHit -> WinEmerald.copy(alpha = 0.55f)
              else -> Color.Transparent
            },
          shape = RoundedCornerShape(8.dp),
        )
        .padding(horizontal = 8.dp, vertical = 5.dp),
    verticalAlignment = Alignment.CenterVertically,
    horizontalArrangement = Arrangement.SpaceBetween,
  ) {
    Text(
      text = "…${item.shortPeriod}",
      style = MaterialTheme.typography.labelSmall.copy(
        fontFamily = MonoFontFamily,
        fontSize = 11.sp,
      ),
      color = TextSecondary,
    )

    Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(4.dp)) {
      Text(
        text = item.predicted.label,
        style = MaterialTheme.typography.labelSmall.copy(
          fontWeight = FontWeight.Bold,
          fontSize = 11.sp,
        ),
        color = predColor,
      )
      if (item.predictedNumbers.isNotEmpty()) {
        Text(
          text = item.predictedNumbers.joinToString("/") { "#$it" },
          style = MaterialTheme.typography.labelSmall.copy(
            fontFamily = MonoFontFamily,
            fontSize = 10.sp,
          ),
          color = if (item.isNumberHit) WinEmerald else TextSecondary,
        )
      }
      if (item.actualDigit != null) {
        Text(
          text = "→${item.actualDigit}",
          style = MaterialTheme.typography.labelSmall.copy(
            fontFamily = MonoFontFamily,
            fontSize = 10.sp,
          ),
          color = TextMuted,
        )
      }
    }

    Box(
      modifier =
        Modifier
          .clip(RoundedCornerShape(5.dp))
          .background(outcomeColor.copy(alpha = 0.18f))
          .border(0.75.dp, outcomeColor.copy(alpha = 0.55f), RoundedCornerShape(5.dp))
          .padding(horizontal = 6.dp, vertical = 2.dp),
    ) {
      Text(
        text = outcomeLabel,
        style = MaterialTheme.typography.labelSmall.copy(
          fontWeight = FontWeight.Bold,
          fontSize = 10.sp,
        ),
        color = outcomeColor,
      )
    }
  }
}
