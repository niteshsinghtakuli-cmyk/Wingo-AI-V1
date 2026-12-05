package com.example.ui.theme

import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable

private val WinGoDarkColorScheme =
  darkColorScheme(
    primary = SmallCyan,
    onPrimary = ObsidianBg,
    primaryContainer = SmallCyanContainer,
    onPrimaryContainer = SmallCyanBright,
    secondary = BigAmber,
    onSecondary = ObsidianBg,
    secondaryContainer = BigAmberContainer,
    onSecondaryContainer = BigAmberBright,
    tertiary = WinEmerald,
    onTertiary = ObsidianBg,
    tertiaryContainer = WinEmeraldContainer,
    onTertiaryContainer = WinEmerald,
    error = LoseCoral,
    onError = ObsidianBg,
    errorContainer = LoseCoralContainer,
    onErrorContainer = LoseCoral,
    background = ObsidianBg,
    onBackground = TextPrimary,
    surface = ObsidianSurface,
    onSurface = TextPrimary,
    surfaceVariant = ObsidianSurfaceElevated,
    onSurfaceVariant = TextSecondary,
    outline = ObsidianOutline,
    outlineVariant = ObsidianOutlineSubtle,
  )

@Composable
fun WinGoPulseTheme(content: @Composable () -> Unit) {
  MaterialTheme(
    colorScheme = WinGoDarkColorScheme,
    typography = AppTypography,
    content = content,
  )
}
