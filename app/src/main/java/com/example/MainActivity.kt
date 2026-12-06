package com.example

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.provider.Settings
import androidx.activity.ComponentActivity
import androidx.activity.SystemBarStyle
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.viewModels
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.core.content.ContextCompat
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.compose.LocalLifecycleOwner
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.example.overlay.OverlayHudService
import com.example.ui.MainViewModel
import com.example.ui.WinGoDashboardScreen
import com.example.ui.theme.WinGoPulseTheme

class MainActivity : ComponentActivity() {

  private val app by lazy { application as WinGoPulseApp }

  private val viewModel: MainViewModel by viewModels {
    MainViewModel.Factory(
      repository = app.syncRepository,
      hudPreferences = app.hudPreferences,
    )
  }

  override fun onCreate(savedInstanceState: Bundle?) {
    super.onCreate(savedInstanceState)
    enableEdgeToEdge(
      statusBarStyle = SystemBarStyle.dark(android.graphics.Color.TRANSPARENT),
      navigationBarStyle = SystemBarStyle.dark(android.graphics.Color.TRANSPARENT),
    )

    setContent {
      WinGoPulseTheme {
        val liveState by viewModel.liveState.collectAsStateWithLifecycle()
        val hudOpacity by viewModel.hudOpacity.collectAsStateWithLifecycle()
        val sureshotSoundEnabled by viewModel.sureshotSoundEnabled.collectAsStateWithLifecycle()
        var hasOverlayPermission by remember { mutableStateOf(Settings.canDrawOverlays(this)) }

        val notificationPermissionLauncher =
          rememberLauncherForActivityResult(
            contract = ActivityResultContracts.RequestPermission(),
          ) { _ ->
            // Start the overlay regardless of notification permission so the user isn't blocked.
            if (Settings.canDrawOverlays(this)) {
              OverlayHudService.start(this)
            }
          }

        val lifecycleOwner = LocalLifecycleOwner.current
        DisposableEffect(lifecycleOwner) {
          val observer = LifecycleEventObserver { _, event ->
            when (event) {
              Lifecycle.Event.ON_START -> {
                app.syncRepository.acquireLiveSync()
              }
              Lifecycle.Event.ON_RESUME -> {
                hasOverlayPermission = Settings.canDrawOverlays(this@MainActivity)
              }
              Lifecycle.Event.ON_STOP -> {
                app.syncRepository.releaseLiveSync()
              }
              else -> Unit
            }
          }
          lifecycleOwner.lifecycle.addObserver(observer)
          onDispose { lifecycleOwner.lifecycle.removeObserver(observer) }
        }

        WinGoDashboardScreen(
          state = liveState,
          hudOpacity = hudOpacity,
          sureshotSoundEnabled = sureshotSoundEnabled,
          hasOverlayPermission = hasOverlayPermission,
          onGrantOverlayPermission = { openOverlayPermissionSettings() },
          onToggleOverlay = {
            if (liveState.isOverlayActive) {
              OverlayHudService.stop(this)
            } else if (!Settings.canDrawOverlays(this)) {
              openOverlayPermissionSettings()
            } else if (
              Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
                ContextCompat.checkSelfPermission(this, Manifest.permission.POST_NOTIFICATIONS) !=
                  PackageManager.PERMISSION_GRANTED
            ) {
              notificationPermissionLauncher.launch(Manifest.permission.POST_NOTIFICATIONS)
            } else {
              OverlayHudService.start(this)
            }
          },
          onOpacityChange = viewModel::updateHudOpacity,
          onToggleSureshotSound = viewModel::toggleSureshotSound,
          onRefreshFeed = viewModel::refreshFeed,
          onClearHistory = viewModel::clearHistory,
        )
      }
    }
  }

  private fun openOverlayPermissionSettings() {
    val intent =
      Intent(
        Settings.ACTION_MANAGE_OVERLAY_PERMISSION,
        Uri.parse("package:$packageName"),
      )
    startActivity(intent)
  }
}
