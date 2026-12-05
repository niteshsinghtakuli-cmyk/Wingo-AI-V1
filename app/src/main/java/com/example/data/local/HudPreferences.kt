package com.example.data.local

import android.content.Context
import androidx.datastore.preferences.core.edit
import androidx.datastore.preferences.core.floatPreferencesKey
import androidx.datastore.preferences.preferencesDataStore
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.map

private val Context.hudDataStore by preferencesDataStore(name = "wingo_hud_prefs")

class HudPreferences(private val context: Context) {

  val hudOpacity: Flow<Float> =
    context.hudDataStore.data.map { prefs ->
      (prefs[KEY_HUD_OPACITY] ?: DEFAULT_OPACITY).coerceIn(MIN_OPACITY, MAX_OPACITY)
    }

  suspend fun setHudOpacity(value: Float) {
    val clamped = value.coerceIn(MIN_OPACITY, MAX_OPACITY)
    context.hudDataStore.edit { prefs -> prefs[KEY_HUD_OPACITY] = clamped }
  }

  companion object {
    private val KEY_HUD_OPACITY = floatPreferencesKey("hud_opacity")
    const val DEFAULT_OPACITY = 0.74f
    const val MIN_OPACITY = 0.45f
    const val MAX_OPACITY = 0.92f
  }
}
