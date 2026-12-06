package com.example.overlay

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.graphics.PixelFormat
import android.os.Build
import android.os.IBinder
import android.provider.Settings
import android.view.Gravity
import android.view.WindowManager
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.ui.platform.ComposeView
import androidx.compose.ui.platform.ViewCompositionStrategy
import androidx.core.app.NotificationCompat
import androidx.core.app.ServiceCompat
import androidx.core.content.ContextCompat
import androidx.lifecycle.setViewTreeLifecycleOwner
import androidx.lifecycle.setViewTreeViewModelStoreOwner
import androidx.savedstate.setViewTreeSavedStateRegistryOwner
import com.example.MainActivity
import com.example.R
import com.example.WinGoPulseApp
import com.example.data.local.HudPreferences
import com.example.ui.theme.WinGoPulseTheme
import kotlin.math.roundToInt
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch

class OverlayHudService : Service() {

  private lateinit var windowManager: WindowManager
  private var overlayView: ComposeView? = null
  private var layoutParams: WindowManager.LayoutParams? = null
  private var lifecycleOwner: OverlayLifecycleOwner? = null
  private val serviceScope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)

  private val isExpandedState = mutableStateOf(false)
  private var acquiredSync = false

  override fun onBind(intent: Intent?): IBinder? = null

  override fun onCreate() {
    super.onCreate()
    windowManager = getSystemService(WINDOW_SERVICE) as WindowManager
    createNotificationChannel()
  }

  override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
    if (intent?.action == ACTION_STOP) {
      stopSelf()
      return START_NOT_STICKY
    }

    if (!Settings.canDrawOverlays(this)) {
      stopSelf()
      return START_NOT_STICKY
    }

    val notification = buildNotification(getString(R.string.label_syncing))
    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
      ServiceCompat.startForeground(
        this,
        NOTIFICATION_ID,
        notification,
        ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC,
      )
    } else {
      startForeground(NOTIFICATION_ID, notification)
    }

    val app = application as WinGoPulseApp
    if (!acquiredSync) {
      acquiredSync = true
      app.syncRepository.acquireLiveSync()
      app.syncRepository.setOverlayActive(true)
      observeNotificationUpdates(app)
    }

    if (overlayView == null) {
      attachOverlayView(app)
    }

    return START_STICKY
  }

  private fun observeNotificationUpdates(app: WinGoPulseApp) {
    serviceScope.launch {
      var lastSummary = ""
      app.syncRepository.liveState.collect { state ->
        val pred = state.currentPrediction ?: return@collect
        val shortPeriod =
          if (pred.upcomingPeriod.length > 5) pred.upcomingPeriod.takeLast(5) else pred.upcomingPeriod
        val summary =
          if (pred.isSureshot) {
            getString(
              R.string.notif_text_format,
              "…$shortPeriod",
              "${pred.prediction.label} [${pred.formattedNumbers}]",
              pred.accuracyPercent,
            )
          } else {
            getString(R.string.notif_text_skip_format, "…$shortPeriod")
          }
        if (summary != lastSummary) {
          lastSummary = summary
          val nm = getSystemService(NOTIFICATION_SERVICE) as NotificationManager
          nm.notify(NOTIFICATION_ID, buildNotification(summary))
        }
      }
    }
  }

  private fun attachOverlayView(app: WinGoPulseApp) {
    val owner = OverlayLifecycleOwner().also { it.onCreate() }
    lifecycleOwner = owner

    val overlayType =
      if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
        WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY
      } else {
        @Suppress("DEPRECATION")
        WindowManager.LayoutParams.TYPE_PHONE
      }

    val dm = resources.displayMetrics
    val params =
      WindowManager.LayoutParams(
        WindowManager.LayoutParams.WRAP_CONTENT,
        WindowManager.LayoutParams.WRAP_CONTENT,
        overlayType,
        WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or
          WindowManager.LayoutParams.FLAG_NOT_TOUCH_MODAL or
          WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN,
        PixelFormat.TRANSLUCENT,
      ).apply {
        gravity = Gravity.TOP or Gravity.START
        x = (dm.widthPixels - (76 * dm.density).roundToInt()).coerceAtLeast(16)
        y = (dm.heightPixels * 0.24f).roundToInt()
      }
    layoutParams = params

    val composeView =
      ComposeView(this).apply {
        setViewCompositionStrategy(ViewCompositionStrategy.DisposeOnDetachedFromWindow)
        setViewTreeLifecycleOwner(owner)
        setViewTreeSavedStateRegistryOwner(owner)
        setViewTreeViewModelStoreOwner(owner)

        setContent {
          WinGoPulseTheme {
            val liveState by app.syncRepository.liveState.collectAsState()
            val hudOpacity by
              app.hudPreferences.hudOpacity.collectAsState(initial = HudPreferences.DEFAULT_OPACITY)

            FloatingHudRoot(
              state = liveState,
              isExpanded = isExpandedState.value,
              hudOpacity = hudOpacity,
              onExpand = {
                isExpandedState.value = true
                clampPositionToScreen(expanded = true)
              },
              onCollapse = {
                isExpandedState.value = false
                clampPositionToScreen(expanded = false)
              },
              onClose = { stopSelf() },
              onDragDelta = { dx, dy -> updateOverlayPosition(dx, dy) },
            )
          }
        }
      }

    overlayView = composeView
    runCatching { windowManager.addView(composeView, params) }
      .onFailure { stopSelf() }
  }

  private fun updateOverlayPosition(dx: Float, dy: Float) {
    val params = layoutParams ?: return
    val view = overlayView ?: return
    val dm = resources.displayMetrics
    val viewW = view.width.takeIf { it > 0 } ?: (64 * dm.density).roundToInt()
    val viewH = view.height.takeIf { it > 0 } ?: (64 * dm.density).roundToInt()

    val maxX = (dm.widthPixels - viewW).coerceAtLeast(0)
    val maxY = (dm.heightPixels - viewH).coerceAtLeast(0)

    params.x = (params.x + dx.roundToInt()).coerceIn(0, maxX)
    params.y = (params.y + dy.roundToInt()).coerceIn(0, maxY)

    runCatching { windowManager.updateViewLayout(view, params) }
  }

  private fun clampPositionToScreen(expanded: Boolean) {
    val params = layoutParams ?: return
    val view = overlayView ?: return
    val dm = resources.displayMetrics
    val approxWidth =
      if (expanded) (272 * dm.density).roundToInt() else (64 * dm.density).roundToInt()
    val approxHeight =
      if (expanded) (340 * dm.density).roundToInt() else (64 * dm.density).roundToInt()

    params.x = params.x.coerceIn(0, (dm.widthPixels - approxWidth).coerceAtLeast(0))
    params.y = params.y.coerceIn((28 * dm.density).roundToInt(), (dm.heightPixels - approxHeight).coerceAtLeast(0))

    runCatching { windowManager.updateViewLayout(view, params) }
  }

  private fun createNotificationChannel() {
    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
      val channel =
        NotificationChannel(
          CHANNEL_ID,
          getString(R.string.notif_channel_name),
          NotificationManager.IMPORTANCE_LOW,
        ).apply {
          description = getString(R.string.notif_channel_desc)
          setShowBadge(false)
        }
      val nm = getSystemService(NOTIFICATION_SERVICE) as NotificationManager
      nm.createNotificationChannel(channel)
    }
  }

  private fun buildNotification(contentText: String): Notification {
    val openIntent =
      Intent(this, MainActivity::class.java).apply {
        flags = Intent.FLAG_ACTIVITY_SINGLE_TOP or Intent.FLAG_ACTIVITY_CLEAR_TOP
      }
    val openPendingIntent =
      PendingIntent.getActivity(
        this,
        0,
        openIntent,
        PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
      )

    val stopIntent = Intent(this, OverlayHudService::class.java).apply { action = ACTION_STOP }
    val stopPendingIntent =
      PendingIntent.getService(
        this,
        1,
        stopIntent,
        PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
      )

    return NotificationCompat.Builder(this, CHANNEL_ID)
      .setSmallIcon(R.mipmap.ic_launcher)
      .setContentTitle(getString(R.string.notif_title))
      .setContentText(contentText)
      .setOngoing(true)
      .setSilent(true)
      .setContentIntent(openPendingIntent)
      .addAction(0, getString(R.string.notif_action_stop), stopPendingIntent)
      .build()
  }

  override fun onDestroy() {
    val app = application as WinGoPulseApp
    if (acquiredSync) {
      acquiredSync = false
      app.syncRepository.setOverlayActive(false)
      app.syncRepository.releaseLiveSync()
    }
    overlayView?.let { view ->
      runCatching { windowManager.removeView(view) }
    }
    overlayView = null
    lifecycleOwner?.onDestroy()
    lifecycleOwner = null
    serviceScope.cancel()
    super.onDestroy()
  }

  companion object {
    private const val CHANNEL_ID = "wingo_pulse_hud_channel"
    private const val NOTIFICATION_ID = 1042
    const val ACTION_STOP = "com.example.overlay.ACTION_STOP"

    fun start(context: Context) {
      val intent = Intent(context, OverlayHudService::class.java)
      ContextCompat.startForegroundService(context, intent)
    }

    fun stop(context: Context) {
      val intent = Intent(context, OverlayHudService::class.java).apply { action = ACTION_STOP }
      context.stopService(intent)
    }
  }
}
