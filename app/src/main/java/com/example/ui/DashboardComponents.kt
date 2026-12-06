package com.example.ui

import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.expandVertically
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.shrinkVertically
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.VolumeOff
import androidx.compose.material.icons.automirrored.rounded.VolumeUp
import androidx.compose.material.icons.rounded.ExpandLess
import androidx.compose.material.icons.rounded.ExpandMore
import androidx.compose.material.icons.rounded.Layers
import androidx.compose.material.icons.rounded.PlayArrow
import androidx.compose.material.icons.rounded.Security
import androidx.compose.material.icons.rounded.Stop
import androidx.compose.material.icons.rounded.Tune
import androidx.compose.material.icons.rounded.Visibility
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.Switch
import androidx.compose.material3.SwitchDefaults
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.example.R
import com.example.data.local.HudPreferences
import com.example.model.BigSmall
import com.example.model.DrawResult
import com.example.model.FactorScore
import com.example.model.ParoliCycleStats
import com.example.model.PredictionHistoryItem
import com.example.model.PredictionOutcome
import com.example.model.SyncPhase
import com.example.model.WinGoColor
import com.example.model.WinGoLiveState
import com.example.ui.theme.BigAmber
import com.example.ui.theme.LivePulseTeal
import com.example.ui.theme.LoseCoral
import com.example.ui.theme.MonoFontFamily
import com.example.ui.theme.ObsidianBg
import com.example.ui.theme.ObsidianOutline
import com.example.ui.theme.ObsidianSurface
import com.example.ui.theme.ObsidianSurfaceElevated
import com.example.ui.theme.SmallCyan
import com.example.ui.theme.TextMuted
import com.example.ui.theme.TextPrimary
import com.example.ui.theme.TextSecondary
import com.example.ui.theme.WarningGold
import com.example.ui.theme.WinEmerald
import kotlin.math.roundToInt

@Composable
fun LivePredictionHeroCard(
  state: WinGoLiveState,
  onRetry: () -> Unit,
  modifier: Modifier = Modifier,
) {
  val prediction = state.currentPrediction
  val isSureshot = prediction?.isSureshot == true
  val accentColor =
    when {
      prediction == null -> LivePulseTeal
      !isSureshot -> WarningGold
      prediction.prediction == BigSmall.BIG -> BigAmber
      else -> SmallCyan
    }
  var showFactors by rememberSaveable { mutableStateOf(false) }

  val cardShape = RoundedCornerShape(22.dp)

  Column(
    modifier =
      modifier
        .fillMaxWidth()
        .clip(cardShape)
        .background(ObsidianSurface)
        .drawBehind {
          drawCircle(
            brush =
              Brush.radialGradient(
                colors = listOf(accentColor.copy(alpha = 0.20f), Color.Transparent),
                center = Offset(size.width * 0.22f, size.height * 0.28f),
                radius = size.width * 0.72f,
              ),
          )
        }
        .border(1.dp, accentColor.copy(alpha = 0.36f), cardShape)
        .padding(18.dp)
        .testTag("live_prediction_card"),
  ) {
    // Top Row: Upcoming Period + Online ML Gen badge + 1-Minute Countdown Dial
    Row(
      modifier = Modifier.fillMaxWidth(),
      verticalAlignment = Alignment.CenterVertically,
      horizontalArrangement = Arrangement.SpaceBetween,
    ) {
      Column(modifier = Modifier.weight(1f)) {
        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
          Text(
            text = stringResource(R.string.label_upcoming_period),
            style = MaterialTheme.typography.labelSmall,
            color = TextMuted,
          )
          if (prediction != null) {
            Box(
              modifier =
                Modifier
                  .clip(RoundedCornerShape(5.dp))
                  .background(ObsidianSurfaceElevated)
                  .border(0.75.dp, ObsidianOutline, RoundedCornerShape(5.dp))
                  .padding(horizontal = 6.dp, vertical = 1.dp),
            ) {
              Text(
                text = "ML Gen #${prediction.mlGeneration}",
                style = MaterialTheme.typography.labelSmall.copy(
                  fontFamily = MonoFontFamily,
                  fontSize = 9.sp,
                ),
                color = SmallCyan,
              )
            }
          }
        }
        Spacer(modifier = Modifier.height(3.dp))
        Text(
          text = prediction?.upcomingPeriod ?: stringResource(R.string.label_syncing),
          style = MaterialTheme.typography.titleMedium.copy(
            fontFamily = MonoFontFamily,
            fontWeight = FontWeight.Bold,
            fontSize = 15.sp,
          ),
          color = TextPrimary,
          maxLines = 1,
          overflow = TextOverflow.Ellipsis,
          modifier = Modifier.testTag("dashboard_period_text"),
        )
      }

      Spacer(modifier = Modifier.width(12.dp))

      CountdownRingDial(
        secondsRemaining = state.secondsRemaining,
        syncPhase = state.syncPhase,
        accentColor = accentColor,
      )
    }

    Spacer(modifier = Modifier.height(16.dp))

    // Hero SURESHOT Prediction OR SKIP Banner
    if (prediction == null || isSureshot) {
      Column(
        modifier =
          Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(16.dp))
            .background(accentColor.copy(alpha = 0.11f))
            .border(1.dp, accentColor.copy(alpha = 0.34f), RoundedCornerShape(16.dp))
            .padding(horizontal = 16.dp, vertical = 14.dp),
      ) {
        Row(
          modifier = Modifier.fillMaxWidth(),
          verticalAlignment = Alignment.CenterVertically,
          horizontalArrangement = Arrangement.SpaceBetween,
        ) {
          Column(modifier = Modifier.weight(1f)) {
            Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(6.dp)) {
              Text(
                text = stringResource(R.string.label_next_prediction),
                style = MaterialTheme.typography.labelSmall,
                color = TextSecondary,
              )
              Box(
                modifier =
                  Modifier
                    .clip(RoundedCornerShape(5.dp))
                    .background(WinEmerald.copy(alpha = 0.18f))
                    .border(0.75.dp, WinEmerald.copy(alpha = 0.55f), RoundedCornerShape(5.dp))
                    .padding(horizontal = 6.dp, vertical = 1.dp),
              ) {
                Text(
                  text = "★ SURESHOT",
                  style = MaterialTheme.typography.labelSmall.copy(
                    fontWeight = FontWeight.Bold,
                    fontSize = 9.sp,
                  ),
                  color = WinEmerald,
                )
              }
            }
            Spacer(modifier = Modifier.height(2.dp))
            Text(
              text = prediction?.prediction?.label ?: "—",
              style = MaterialTheme.typography.displayMedium.copy(
                fontWeight = FontWeight.Bold,
                fontSize = 38.sp,
                lineHeight = 40.sp,
              ),
              color = accentColor,
              modifier = Modifier.testTag("dashboard_prediction_text"),
            )
            if (prediction != null) {
              Spacer(modifier = Modifier.height(6.dp))
              val insight = prediction.patternInsight
              val badgeColor = if (insight?.isBreakSignal == true) WarningGold else accentColor
              Box(
                modifier =
                  Modifier
                    .clip(RoundedCornerShape(6.dp))
                    .background(ObsidianBg.copy(alpha = 0.65f))
                    .border(0.75.dp, badgeColor.copy(alpha = 0.50f), RoundedCornerShape(6.dp))
                    .padding(horizontal = 8.dp, vertical = 3.dp),
              ) {
                Text(
                  text =
                    if (insight != null) {
                      "${insight.patternName} · ${insight.actionLabel}"
                    } else {
                      "${prediction.regimeTag} · ${prediction.sampleSize} rounds"
                    },
                  style = MaterialTheme.typography.labelSmall,
                  color = badgeColor,
                )
              }
            }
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
              style = MaterialTheme.typography.headlineMedium.copy(
                fontFamily = MonoFontFamily,
                fontWeight = FontWeight.Bold,
                fontSize = 30.sp,
              ),
              color = TextPrimary,
              modifier = Modifier.testTag("dashboard_accuracy_text"),
            )
            Spacer(modifier = Modifier.height(6.dp))
            Box(
              modifier =
                Modifier
                  .width(88.dp)
                  .height(6.dp)
                  .clip(CircleShape)
                  .background(ObsidianBg.copy(alpha = 0.7f)),
            ) {
              val fraction = ((prediction?.accuracyPercent ?: 0).coerceIn(0, 100)) / 100f
              Box(
                modifier =
                  Modifier
                    .fillMaxWidth(fraction)
                    .height(6.dp)
                    .clip(CircleShape)
                    .background(accentColor),
              )
            }
          }
        }

        // 2-Number High-Profit Targets Section
        if (prediction != null && prediction.predictedNumbers.isNotEmpty()) {
          Spacer(modifier = Modifier.height(12.dp))
          Row(
            modifier =
              Modifier
                .fillMaxWidth()
                .clip(RoundedCornerShape(12.dp))
                .background(ObsidianBg.copy(alpha = 0.65f))
                .border(0.75.dp, ObsidianOutline, RoundedCornerShape(12.dp))
                .padding(horizontal = 12.dp, vertical = 10.dp)
                .testTag("two_numbers_panel"),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween,
          ) {
            Column {
              Text(
                text = stringResource(R.string.label_two_numbers),
                style = MaterialTheme.typography.labelSmall,
                color = TextSecondary,
              )
              Spacer(modifier = Modifier.height(2.dp))
              val colorTint = if (prediction.predictedColor == WinGoColor.GREEN) WinEmerald else LoseCoral
              Text(
                text = "${prediction.predictedColor.label} × ${prediction.prediction.label} Fit (${prediction.numberAccuracyPercent}%)",
                style = MaterialTheme.typography.bodySmall.copy(fontSize = 11.sp),
                color = colorTint,
              )
            }

            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
              prediction.predictedNumbers.forEach { digit ->
                Box(
                  modifier =
                    Modifier
                      .clip(RoundedCornerShape(10.dp))
                      .background(accentColor.copy(alpha = 0.20f))
                      .border(1.dp, accentColor.copy(alpha = 0.65f), RoundedCornerShape(10.dp))
                      .padding(horizontal = 14.dp, vertical = 6.dp),
                  contentAlignment = Alignment.Center,
                ) {
                  Text(
                    text = "#$digit",
                    style = MaterialTheme.typography.titleMedium.copy(
                      fontFamily = MonoFontFamily,
                      fontWeight = FontWeight.Bold,
                      fontSize = 18.sp,
                    ),
                    color = accentColor,
                  )
                }
              }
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
            .clip(RoundedCornerShape(16.dp))
            .background(WarningGold.copy(alpha = 0.11f))
            .border(1.dp, WarningGold.copy(alpha = 0.45f), RoundedCornerShape(16.dp))
            .padding(horizontal = 16.dp, vertical = 14.dp),
      ) {
        Row(
          modifier = Modifier.fillMaxWidth(),
          verticalAlignment = Alignment.CenterVertically,
          horizontalArrangement = Arrangement.SpaceBetween,
        ) {
          Column {
            Text(
              text = stringResource(R.string.label_wait_sureshot),
              style = MaterialTheme.typography.labelSmall,
              color = WarningGold,
            )
            Spacer(modifier = Modifier.height(2.dp))
            Text(
              text = stringResource(R.string.label_skip_round),
              style = MaterialTheme.typography.headlineMedium.copy(
                fontWeight = FontWeight.Bold,
                fontSize = 28.sp,
              ),
              color = WarningGold,
              modifier = Modifier.testTag("dashboard_prediction_text"),
            )
          }
          Box(
            modifier =
              Modifier
                .clip(RoundedCornerShape(8.dp))
                .background(ObsidianBg.copy(alpha = 0.7f))
                .border(0.75.dp, ObsidianOutline, RoundedCornerShape(8.dp))
                .padding(horizontal = 10.dp, vertical = 6.dp),
          ) {
            Text(
              text = "Edge ${prediction.accuracyPercent}%",
              style = MaterialTheme.typography.labelMedium.copy(fontFamily = MonoFontFamily),
              color = TextSecondary,
            )
          }
        }
        Spacer(modifier = Modifier.height(8.dp))
        Text(
          text = prediction.skipReason ?: "Low multi-modal agreement — skipping to protect Sureshot win rate.",
          style = MaterialTheme.typography.bodySmall,
          color = TextSecondary,
        )
      }
    }

    if (prediction?.patternInsight != null) {
      Spacer(modifier = Modifier.height(10.dp))
      Row(
        modifier =
          Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(10.dp))
            .background(ObsidianSurfaceElevated)
            .padding(horizontal = 12.dp, vertical = 8.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.SpaceBetween,
      ) {
        Text(
          text = prediction.patternInsight.detail,
          style = MaterialTheme.typography.bodySmall.copy(fontSize = 11.sp),
          color = TextSecondary,
          maxLines = 1,
          overflow = TextOverflow.Ellipsis,
          modifier = Modifier.weight(1f),
        )
        Spacer(modifier = Modifier.width(8.dp))
        Text(
          text = "${prediction.sampleSize}R",
          style = MaterialTheme.typography.labelSmall.copy(fontFamily = MonoFontFamily),
          color = TextMuted,
        )
      }
    }

    if (state.errorMessage != null) {
      Spacer(modifier = Modifier.height(10.dp))
      Row(
        modifier =
          Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(10.dp))
            .background(LoseCoral.copy(alpha = 0.14f))
            .border(0.75.dp, LoseCoral.copy(alpha = 0.45f), RoundedCornerShape(10.dp))
            .padding(horizontal = 12.dp, vertical = 8.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.SpaceBetween,
      ) {
        Text(
          text = state.errorMessage,
          style = MaterialTheme.typography.bodySmall,
          color = LoseCoral,
          maxLines = 1,
          overflow = TextOverflow.Ellipsis,
          modifier = Modifier.weight(1f),
        )
        Spacer(modifier = Modifier.width(8.dp))
        Text(
          text = stringResource(R.string.btn_retry),
          style = MaterialTheme.typography.labelLarge,
          color = TextPrimary,
          modifier =
            Modifier
              .clip(RoundedCornerShape(6.dp))
              .clickable(onClick = onRetry)
              .padding(horizontal = 8.dp, vertical = 4.dp)
              .testTag("retry_feed_button"),
        )
      }
    }

    // Collapsible 6-Module Adaptive ML + Color/Number Breakdown
    if (prediction != null && prediction.factors.isNotEmpty()) {
      Spacer(modifier = Modifier.height(12.dp))
      Row(
        modifier =
          Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(10.dp))
            .clickable { showFactors = !showFactors }
            .padding(vertical = 6.dp, horizontal = 4.dp)
            .testTag("toggle_factors_button"),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.SpaceBetween,
      ) {
        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(6.dp)) {
          Icon(
            imageVector = Icons.Rounded.Tune,
            contentDescription = stringResource(R.string.cd_toggle_factors),
            tint = TextSecondary,
            modifier = Modifier.size(16.dp),
          )
          Text(
            text = stringResource(R.string.section_signal_factors),
            style = MaterialTheme.typography.labelLarge,
            color = TextSecondary,
          )
        }
        Icon(
          imageVector = if (showFactors) Icons.Rounded.ExpandLess else Icons.Rounded.ExpandMore,
          contentDescription = stringResource(R.string.cd_toggle_factors),
          tint = TextSecondary,
          modifier = Modifier.size(20.dp),
        )
      }

      AnimatedVisibility(
        visible = showFactors,
        enter = expandVertically() + fadeIn(),
        exit = shrinkVertically() + fadeOut(),
      ) {
        Column(
          modifier = Modifier.fillMaxWidth().padding(top = 6.dp),
          verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
          prediction.factors.forEach { factor ->
            FactorBreakdownRow(factor = factor)
          }
        }
      }
    }
  }
}

@Composable
private fun CountdownRingDial(
  secondsRemaining: Int,
  syncPhase: SyncPhase,
  accentColor: Color,
) {
  val progress = (secondsRemaining.coerceIn(0, 60) / 60f)
  val ringColor =
    when {
      syncPhase == SyncPhase.SETTLING -> WarningGold
      secondsRemaining <= 5 -> WarningGold
      else -> accentColor
    }

  Box(modifier = Modifier.size(56.dp), contentAlignment = Alignment.Center) {
    Canvas(modifier = Modifier.size(56.dp)) {
      val strokePx = 4.dp.toPx()
      val inset = strokePx / 2f
      val arcSize = Size(size.width - strokePx, size.height - strokePx)
      drawArc(
        color = ObsidianOutline,
        startAngle = 0f,
        sweepAngle = 360f,
        useCenter = false,
        topLeft = Offset(inset, inset),
        size = arcSize,
        style = Stroke(width = strokePx, cap = StrokeCap.Round),
      )
      drawArc(
        color = ringColor,
        startAngle = -90f,
        sweepAngle = 360f * progress,
        useCenter = false,
        topLeft = Offset(inset, inset),
        size = arcSize,
        style = Stroke(width = strokePx, cap = StrokeCap.Round),
      )
    }
    Column(horizontalAlignment = Alignment.CenterHorizontally) {
      Text(
        text = if (syncPhase == SyncPhase.SETTLING) "SYNC" else "${secondsRemaining}s",
        style = MaterialTheme.typography.labelLarge.copy(
          fontFamily = MonoFontFamily,
          fontWeight = FontWeight.Bold,
          fontSize = if (syncPhase == SyncPhase.SETTLING) 11.sp else 14.sp,
        ),
        color = ringColor,
      )
    }
  }
}

@Composable
private fun FactorBreakdownRow(factor: FactorScore) {
  val favorsBig = factor.bigProbability >= 0.5
  val sideColor = if (favorsBig) BigAmber else SmallCyan
  val directionalPct =
    ((if (favorsBig) factor.bigProbability else 1.0 - factor.bigProbability) * 100.0).roundToInt()

  Column(
    modifier =
      Modifier
        .fillMaxWidth()
        .clip(RoundedCornerShape(10.dp))
        .background(ObsidianSurfaceElevated)
        .padding(horizontal = 12.dp, vertical = 8.dp),
  ) {
    Row(
      modifier = Modifier.fillMaxWidth(),
      verticalAlignment = Alignment.CenterVertically,
      horizontalArrangement = Arrangement.SpaceBetween,
    ) {
      Text(
        text = "${factor.name} (${(factor.weight * 100).roundToInt()}% wt)",
        style = MaterialTheme.typography.bodySmall.copy(fontWeight = FontWeight.SemiBold),
        color = TextPrimary,
      )
      Text(
        text = "${if (favorsBig) "BIG" else "SMALL"} $directionalPct%",
        style = MaterialTheme.typography.labelSmall.copy(
          fontFamily = MonoFontFamily,
          fontWeight = FontWeight.Bold,
        ),
        color = sideColor,
      )
    }
    Spacer(modifier = Modifier.height(3.dp))
    Text(
      text = factor.summary,
      style = MaterialTheme.typography.bodySmall.copy(fontSize = 11.sp),
      color = TextMuted,
    )
  }
}

@Composable
fun ParoliCycleCard(
  stats: ParoliCycleStats,
  modifier: Modifier = Modifier,
) {
  val stepColor =
    when (stats.currentStep) {
      1 -> SmallCyan
      2 -> BigAmber
      else -> WinEmerald
    }
  val cardShape = RoundedCornerShape(18.dp)

  Column(
    modifier =
      modifier
        .fillMaxWidth()
        .clip(cardShape)
        .background(ObsidianSurface)
        .border(1.dp, stepColor.copy(alpha = 0.40f), cardShape)
        .padding(horizontal = 14.dp, vertical = 12.dp)
        .testTag("paroli_cycle_card"),
  ) {
    Row(
      modifier = Modifier.fillMaxWidth(),
      verticalAlignment = Alignment.CenterVertically,
      horizontalArrangement = Arrangement.SpaceBetween,
    ) {
      Column(modifier = Modifier.weight(1f)) {
        Text(
          text = stringResource(R.string.section_paroli_tracker),
          style = MaterialTheme.typography.titleSmall,
          color = TextPrimary,
        )
        Spacer(modifier = Modifier.height(2.dp))
        Text(
          text = stringResource(R.string.paroli_subtitle),
          style = MaterialTheme.typography.bodySmall.copy(fontSize = 11.sp),
          color = TextMuted,
        )
      }
      Spacer(modifier = Modifier.width(8.dp))
      Box(
        modifier =
          Modifier
            .clip(RoundedCornerShape(7.dp))
            .background(stepColor.copy(alpha = 0.16f))
            .border(0.75.dp, stepColor.copy(alpha = 0.55f), RoundedCornerShape(7.dp))
            .padding(horizontal = 9.dp, vertical = 4.dp),
      ) {
        Text(
          text = "STEP ${stats.currentStep}/3 · ${stats.compoundMultiplier}x",
          style = MaterialTheme.typography.labelSmall.copy(
            fontFamily = MonoFontFamily,
            fontWeight = FontWeight.Bold,
          ),
          color = stepColor,
        )
      }
    }

    Spacer(modifier = Modifier.height(10.dp))

    Row(
      modifier = Modifier.fillMaxWidth(),
      horizontalArrangement = Arrangement.spacedBy(8.dp),
      verticalAlignment = Alignment.CenterVertically,
    ) {
      for (stepIdx in 1..3) {
        val isWon = stepIdx <= stats.currentWinChain
        val isCurrentTarget = stepIdx == stats.currentStep
        val pillColor =
          when {
            isWon -> WinEmerald
            isCurrentTarget -> stepColor
            else -> ObsidianOutline
          }
        val multLabel =
          when (stepIdx) {
            1 -> "1x Entry"
            2 -> "2x Compound"
            else -> "4x Cycle Win"
          }
        Row(
          modifier =
            Modifier
              .weight(1f)
              .clip(RoundedCornerShape(8.dp))
              .background(
                if (isWon) WinEmerald.copy(alpha = 0.15f)
                else if (isCurrentTarget) stepColor.copy(alpha = 0.12f)
                else ObsidianSurfaceElevated
              )
              .border(
                width = 1.dp,
                color =
                  if (isWon) WinEmerald.copy(alpha = 0.55f)
                  else if (isCurrentTarget) stepColor.copy(alpha = 0.55f)
                  else ObsidianOutline.copy(alpha = 0.5f),
                shape = RoundedCornerShape(8.dp),
              )
              .padding(horizontal = 8.dp, vertical = 6.dp),
          verticalAlignment = Alignment.CenterVertically,
          horizontalArrangement = Arrangement.Center,
        ) {
          Box(
            modifier =
              Modifier
                .size(7.dp)
                .clip(CircleShape)
                .background(pillColor),
          )
          Spacer(modifier = Modifier.width(5.dp))
          Text(
            text = multLabel,
            style = MaterialTheme.typography.labelSmall.copy(
              fontSize = 10.sp,
              fontWeight = if (isWon || isCurrentTarget) FontWeight.Bold else FontWeight.Medium,
            ),
            color = if (isWon) WinEmerald else if (isCurrentTarget) TextPrimary else TextMuted,
            maxLines = 1,
          )
        }
      }
    }

    Spacer(modifier = Modifier.height(10.dp))

    Row(
      modifier = Modifier.fillMaxWidth(),
      horizontalArrangement = Arrangement.spacedBy(8.dp),
    ) {
      ParoliMetricTile(
        label = stringResource(R.string.paroli_cycles_won_label),
        value = "${stats.completedThreeWinCycles} WON",
        valueColor = WinEmerald,
        modifier = Modifier.weight(1f),
      )
      ParoliMetricTile(
        label = stringResource(R.string.paroli_chain_progress_label),
        value = "${stats.currentWinChain} / 3",
        valueColor = stepColor,
        modifier = Modifier.weight(1f),
      )
      ParoliMetricTile(
        label = stringResource(R.string.paroli_number_hits_label),
        value = "${stats.numberHitsCount} HITS",
        valueColor = BigAmber,
        modifier = Modifier.weight(1f),
      )
    }
  }
}

@Composable
private fun ParoliMetricTile(
  label: String,
  value: String,
  valueColor: Color,
  modifier: Modifier = Modifier,
) {
  Column(
    modifier =
      modifier
        .clip(RoundedCornerShape(10.dp))
        .background(ObsidianSurfaceElevated)
        .padding(horizontal = 10.dp, vertical = 8.dp),
    horizontalAlignment = Alignment.CenterHorizontally,
  ) {
    Text(
      text = label,
      style = MaterialTheme.typography.labelSmall.copy(fontSize = 9.sp),
      color = TextMuted,
      maxLines = 1,
    )
    Spacer(modifier = Modifier.height(3.dp))
    Text(
      text = value,
      style = MaterialTheme.typography.titleMedium.copy(
        fontFamily = MonoFontFamily,
        fontWeight = FontWeight.Bold,
      ),
      color = valueColor,
    )
  }
}

@Composable
fun OverlayControlCard(
  hasOverlayPermission: Boolean,
  isOverlayActive: Boolean,
  hudOpacity: Float,
  sureshotSoundEnabled: Boolean,
  onGrantOverlayPermission: () -> Unit,
  onToggleOverlay: () -> Unit,
  onOpacityChange: (Float) -> Unit,
  onToggleSureshotSound: (Boolean) -> Unit,
  onOpenPreview: () -> Unit,
  modifier: Modifier = Modifier,
) {
  val cardShape = RoundedCornerShape(20.dp)
  val statusColor =
    when {
      isOverlayActive -> WinEmerald
      hasOverlayPermission -> SmallCyan
      else -> WarningGold
    }
  val statusLabel =
    when {
      isOverlayActive -> stringResource(R.string.overlay_active_status)
      hasOverlayPermission -> stringResource(R.string.overlay_permission_granted)
      else -> stringResource(R.string.overlay_permission_required)
    }

  Column(
    modifier =
      modifier
        .fillMaxWidth()
        .clip(cardShape)
        .background(ObsidianSurface)
        .border(1.dp, ObsidianOutline, cardShape)
        .padding(16.dp)
        .testTag("overlay_control_card"),
  ) {
    Row(
      modifier = Modifier.fillMaxWidth(),
      verticalAlignment = Alignment.CenterVertically,
      horizontalArrangement = Arrangement.SpaceBetween,
    ) {
      Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(10.dp)) {
        Box(
          modifier =
            Modifier
              .size(38.dp)
              .clip(RoundedCornerShape(11.dp))
              .background(statusColor.copy(alpha = 0.14f))
              .border(1.dp, statusColor.copy(alpha = 0.4f), RoundedCornerShape(11.dp)),
          contentAlignment = Alignment.Center,
        ) {
          Icon(
            imageVector = Icons.Rounded.Layers,
            contentDescription = null,
            tint = statusColor,
            modifier = Modifier.size(20.dp),
          )
        }
        Column {
          Text(
            text = stringResource(R.string.overlay_card_title),
            style = MaterialTheme.typography.titleMedium,
            color = TextPrimary,
          )
          Text(
            text = statusLabel,
            style = MaterialTheme.typography.labelSmall,
            color = statusColor,
          )
        }
      }

      OutlinedButton(
        onClick = onOpenPreview,
        contentPadding = PaddingValues(horizontal = 10.dp, vertical = 6.dp),
        shape = RoundedCornerShape(10.dp),
        border = androidx.compose.foundation.BorderStroke(1.dp, ObsidianOutline),
        modifier = Modifier.height(36.dp).testTag("preview_hud_button"),
      ) {
        Icon(
          imageVector = Icons.Rounded.Visibility,
          contentDescription = null,
          tint = TextSecondary,
          modifier = Modifier.size(15.dp),
        )
        Spacer(modifier = Modifier.width(5.dp))
        Text(
          text = stringResource(R.string.btn_preview_hud),
          style = MaterialTheme.typography.labelSmall,
          color = TextPrimary,
        )
      }
    }

    Spacer(modifier = Modifier.height(10.dp))
    Text(
      text = stringResource(R.string.overlay_permission_desc),
      style = MaterialTheme.typography.bodySmall,
      color = TextSecondary,
    )

    Spacer(modifier = Modifier.height(14.dp))

    if (!hasOverlayPermission) {
      Button(
        onClick = onGrantOverlayPermission,
        modifier = Modifier.fillMaxWidth().height(48.dp).testTag("grant_overlay_button"),
        shape = RoundedCornerShape(12.dp),
        colors =
          ButtonDefaults.buttonColors(
            containerColor = BigAmber,
            contentColor = ObsidianBg,
          ),
      ) {
        Icon(imageVector = Icons.Rounded.Security, contentDescription = null, modifier = Modifier.size(18.dp))
        Spacer(modifier = Modifier.width(8.dp))
        Text(
          text = stringResource(R.string.btn_grant_overlay),
          style = MaterialTheme.typography.labelLarge.copy(fontWeight = FontWeight.Bold),
        )
      }
    } else {
      Button(
        onClick = onToggleOverlay,
        modifier = Modifier.fillMaxWidth().height(48.dp).testTag("toggle_hud_button"),
        shape = RoundedCornerShape(12.dp),
        colors =
          ButtonDefaults.buttonColors(
            containerColor = if (isOverlayActive) LoseCoral else SmallCyan,
            contentColor = ObsidianBg,
          ),
      ) {
        Icon(
          imageVector = if (isOverlayActive) Icons.Rounded.Stop else Icons.Rounded.PlayArrow,
          contentDescription = null,
          modifier = Modifier.size(20.dp),
        )
        Spacer(modifier = Modifier.width(8.dp))
        Text(
          text =
            if (isOverlayActive) stringResource(R.string.btn_stop_hud)
            else stringResource(R.string.btn_start_hud),
          style = MaterialTheme.typography.labelLarge.copy(fontWeight = FontWeight.Bold),
        )
      }
    }

    Spacer(modifier = Modifier.height(12.dp))
    HorizontalDivider(color = ObsidianOutline.copy(alpha = 0.55f), thickness = 0.75.dp)
    Spacer(modifier = Modifier.height(10.dp))

    // Sureshot Sound Chime Toggle
    Row(
      modifier = Modifier.fillMaxWidth(),
      verticalAlignment = Alignment.CenterVertically,
      horizontalArrangement = Arrangement.SpaceBetween,
    ) {
      Row(
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(8.dp),
        modifier = Modifier.weight(1f),
      ) {
        Icon(
          imageVector =
            if (sureshotSoundEnabled) Icons.AutoMirrored.Rounded.VolumeUp
            else Icons.AutoMirrored.Rounded.VolumeOff,
          contentDescription = null,
          tint = if (sureshotSoundEnabled) WinEmerald else TextMuted,
          modifier = Modifier.size(18.dp),
        )
        Column {
          Text(
            text = stringResource(R.string.sureshot_sound_label),
            style = MaterialTheme.typography.bodySmall.copy(fontWeight = FontWeight.SemiBold),
            color = TextPrimary,
          )
          Text(
            text = stringResource(R.string.sureshot_sound_desc),
            style = MaterialTheme.typography.bodySmall.copy(fontSize = 11.sp),
            color = TextMuted,
          )
        }
      }
      Switch(
        checked = sureshotSoundEnabled,
        onCheckedChange = onToggleSureshotSound,
        colors =
          SwitchDefaults.colors(
            checkedThumbColor = ObsidianBg,
            checkedTrackColor = WinEmerald,
            uncheckedThumbColor = TextMuted,
            uncheckedTrackColor = ObsidianSurfaceElevated,
          ),
        modifier = Modifier.testTag("sureshot_sound_switch"),
      )
    }

    Spacer(modifier = Modifier.height(8.dp))

    // Semi-transparency tuning slider
    Row(
      modifier = Modifier.fillMaxWidth(),
      verticalAlignment = Alignment.CenterVertically,
      horizontalArrangement = Arrangement.SpaceBetween,
    ) {
      Text(
        text = stringResource(R.string.hud_opacity_label),
        style = MaterialTheme.typography.bodySmall.copy(fontWeight = FontWeight.Medium),
        color = TextSecondary,
      )
      Text(
        text = "${(hudOpacity * 100).roundToInt()}%",
        style = MaterialTheme.typography.labelMedium.copy(
          fontFamily = MonoFontFamily,
          color = SmallCyan,
        ),
      )
    }

    Slider(
      value = hudOpacity,
      onValueChange = onOpacityChange,
      valueRange = HudPreferences.MIN_OPACITY..HudPreferences.MAX_OPACITY,
      colors =
        SliderDefaults.colors(
          thumbColor = SmallCyan,
          activeTrackColor = SmallCyan,
          inactiveTrackColor = ObsidianOutline,
        ),
      modifier = Modifier.fillMaxWidth().testTag("hud_opacity_slider"),
    )
  }
}

@Composable
fun RecentDrawsStrip(
  draws: List<DrawResult>,
  modifier: Modifier = Modifier,
) {
  Column(modifier = modifier.fillMaxWidth()) {
    Row(
      modifier = Modifier.fillMaxWidth(),
      verticalAlignment = Alignment.CenterVertically,
      horizontalArrangement = Arrangement.SpaceBetween,
    ) {
      Text(
        text = stringResource(R.string.section_recent_draws),
        style = MaterialTheme.typography.titleSmall,
        color = TextPrimary,
      )
      if (draws.isNotEmpty()) {
        val bigCount = draws.take(10).count { it.size == BigSmall.BIG }
        val smallCount = draws.take(10).size - bigCount
        Text(
          text = "Last ${draws.take(10).size}: ${bigCount}B · ${smallCount}S",
          style = MaterialTheme.typography.labelSmall.copy(fontFamily = MonoFontFamily),
          color = TextSecondary,
        )
      }
    }

    Spacer(modifier = Modifier.height(10.dp))

    if (draws.isEmpty()) {
      Box(
        modifier =
          Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(14.dp))
            .background(ObsidianSurface)
            .border(1.dp, ObsidianOutline, RoundedCornerShape(14.dp))
            .padding(vertical = 18.dp),
        contentAlignment = Alignment.Center,
      ) {
        Text(
          text = stringResource(R.string.label_syncing),
          style = MaterialTheme.typography.bodySmall,
          color = TextMuted,
        )
      }
    } else {
      LazyRow(
        horizontalArrangement = Arrangement.spacedBy(8.dp),
        contentPadding = PaddingValues(end = 4.dp),
        modifier = Modifier.fillMaxWidth().testTag("recent_draws_strip"),
      ) {
        items(draws.take(20), key = { it.issueNumber }) { draw ->
          val accent = if (draw.size == BigSmall.BIG) BigAmber else SmallCyan
          val dotColor = if (draw.primaryColor == WinGoColor.GREEN) WinEmerald else LoseCoral
          Column(
            modifier =
              Modifier
                .width(60.dp)
                .clip(RoundedCornerShape(12.dp))
                .background(ObsidianSurface)
                .border(1.dp, accent.copy(alpha = 0.38f), RoundedCornerShape(12.dp))
                .padding(vertical = 8.dp, horizontal = 6.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
          ) {
            Text(
              text = draw.shortPeriod,
              style = MaterialTheme.typography.labelSmall.copy(fontSize = 9.sp),
              color = TextMuted,
              maxLines = 1,
            )
            Spacer(modifier = Modifier.height(4.dp))
            Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(4.dp)) {
              Box(modifier = Modifier.size(6.dp).clip(CircleShape).background(dotColor))
              Text(
                text = draw.digit.toString(),
                style = MaterialTheme.typography.titleMedium.copy(
                  fontFamily = MonoFontFamily,
                  fontWeight = FontWeight.Bold,
                ),
                color = TextPrimary,
              )
            }
            Spacer(modifier = Modifier.height(4.dp))
            Box(
              modifier =
                Modifier
                  .clip(RoundedCornerShape(5.dp))
                  .background(accent.copy(alpha = 0.18f))
                  .padding(horizontal = 6.dp, vertical = 2.dp),
            ) {
              Text(
                text = draw.size.label,
                style = MaterialTheme.typography.labelSmall.copy(
                  fontSize = 9.sp,
                  fontWeight = FontWeight.Bold,
                ),
                color = accent,
              )
            }
          }
        }
      }
    }
  }
}

@Composable
fun PredictionHistoryCardRow(
  item: PredictionHistoryItem,
  paroliStepLabel: String? = null,
  isCompletedParoliCycleWin: Boolean = false,
) {
  val predColor = if (item.predicted == BigSmall.BIG) BigAmber else SmallCyan
  val outcomeColor =
    when {
      isCompletedParoliCycleWin -> BigAmber
      item.outcome == PredictionOutcome.WIN -> WinEmerald
      item.outcome == PredictionOutcome.LOSE -> LoseCoral
      else -> SmallCyan
    }
  val outcomeLabel =
    when {
      isCompletedParoliCycleWin && item.isNumberHit -> "★ 3-WIN + #HIT"
      isCompletedParoliCycleWin -> "★ 3-WIN CYCLE"
      item.isNumberHit -> "WIN + #HIT"
      item.outcome == PredictionOutcome.WIN -> stringResource(R.string.label_win)
      item.outcome == PredictionOutcome.LOSE -> stringResource(R.string.label_lose)
      else -> stringResource(R.string.label_pending)
    }

  Row(
    modifier =
      Modifier
        .fillMaxWidth()
        .clip(RoundedCornerShape(14.dp))
        .background(ObsidianSurface)
        .border(
          width = 1.dp,
          color =
            when {
              isCompletedParoliCycleWin -> BigAmber.copy(alpha = 0.65f)
              item.isNumberHit -> WinEmerald.copy(alpha = 0.60f)
              else -> ObsidianOutline.copy(alpha = 0.7f)
            },
          shape = RoundedCornerShape(14.dp),
        )
        .padding(horizontal = 14.dp, vertical = 12.dp)
        .testTag("history_row_${item.periodNumber}"),
    verticalAlignment = Alignment.CenterVertically,
    horizontalArrangement = Arrangement.SpaceBetween,
  ) {
    Column(modifier = Modifier.weight(1f)) {
      Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        Text(
          text = item.periodNumber,
          style = MaterialTheme.typography.bodySmall.copy(
            fontFamily = MonoFontFamily,
            fontWeight = FontWeight.SemiBold,
          ),
          color = TextPrimary,
          maxLines = 1,
          overflow = TextOverflow.Ellipsis,
        )
        if (paroliStepLabel != null) {
          Text(
            text = paroliStepLabel,
            style = MaterialTheme.typography.labelSmall.copy(
              fontFamily = MonoFontFamily,
              fontSize = 9.sp,
              fontWeight = FontWeight.Bold,
            ),
            color = if (isCompletedParoliCycleWin) BigAmber else TextMuted,
          )
        }
      }
      Spacer(modifier = Modifier.height(3.dp))
      Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        Text(
          text = "Pred: ${item.predicted.label}",
          style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Bold),
          color = predColor,
        )
        if (item.predictedNumbers.isNotEmpty()) {
          Text(
            text = "[${item.formattedNumbers}]",
            style = MaterialTheme.typography.labelSmall.copy(
              fontFamily = MonoFontFamily,
              fontWeight = FontWeight.SemiBold,
            ),
            color = if (item.isNumberHit) WinEmerald else TextSecondary,
          )
        }
        Text(
          text = "${item.accuracyPercent}%",
          style = MaterialTheme.typography.labelSmall.copy(fontFamily = MonoFontFamily),
          color = TextMuted,
        )
        if (item.actualDigit != null && item.actualSize != null) {
          Text(
            text = "Actual: ${item.actualSize.label} (#${item.actualDigit})",
            style = MaterialTheme.typography.labelSmall,
            color = if (item.isNumberHit) WinEmerald else TextSecondary,
          )
        }
      }
    }

    Spacer(modifier = Modifier.width(10.dp))

    Box(
      modifier =
        Modifier
          .clip(RoundedCornerShape(8.dp))
          .background(outcomeColor.copy(alpha = 0.16f))
          .border(1.dp, outcomeColor.copy(alpha = 0.55f), RoundedCornerShape(8.dp))
          .padding(horizontal = 10.dp, vertical = 5.dp),
    ) {
      Text(
        text = outcomeLabel,
        style = MaterialTheme.typography.labelSmall.copy(
          fontWeight = FontWeight.Bold,
          fontSize = 11.sp,
        ),
        color = outcomeColor,
      )
    }
  }
}
