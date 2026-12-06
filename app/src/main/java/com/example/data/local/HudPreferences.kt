package com.example.data.local

import android.content.Context
import androidx.datastore.preferences.core.booleanPreferencesKey
import androidx.datastore.preferences.core.edit
import androidx.datastore.preferences.core.floatPreferencesKey
import androidx.datastore.preferences.core.intPreferencesKey
import androidx.datastore.preferences.core.stringPreferencesKey
import androidx.datastore.preferences.preferencesDataStore
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.map

private val Context.hudDataStore by preferencesDataStore(name = "wingo_hud_prefs")

data class PersistedMlState(
  val weights: DoubleArray,
  val generationCount: Int,
)

class HudPreferences(private val context: Context) {

  val hudOpacity: Flow<Float> =
    context.hudDataStore.data.map { prefs ->
      (prefs[KEY_HUD_OPACITY] ?: DEFAULT_OPACITY).coerceIn(MIN_OPACITY, MAX_OPACITY)
    }

  val sureshotSoundEnabled: Flow<Boolean> =
    context.hudDataStore.data.map { prefs ->
      prefs[KEY_SURESHOT_SOUND] ?: true
    }

  val mlGenerationCount: Flow<Int> =
    context.hudDataStore.data.map { prefs ->
      prefs[KEY_ML_GENERATION] ?: 1
    }

  suspend fun setHudOpacity(value: Float) {
    val clamped = value.coerceIn(MIN_OPACITY, MAX_OPACITY)
    context.hudDataStore.edit { prefs -> prefs[KEY_HUD_OPACITY] = clamped }
  }

  suspend fun setSureshotSoundEnabled(enabled: Boolean) {
    context.hudDataStore.edit { prefs -> prefs[KEY_SURESHOT_SOUND] = enabled }
  }

  suspend fun loadMlState(featureDimension: Int): Pair<DoubleArray, Int> {
    val prefs = context.hudDataStore.data.first()
    val raw = prefs[KEY_ML_WEIGHTS].orEmpty()
    val gen = prefs[KEY_ML_GENERATION] ?: 1
    if (raw.isBlank()) {
      return DoubleArray(featureDimension) { 0.0 } to gen
    }
    val parsed = raw.split(",").mapNotNull { it.trim().toDoubleOrNull() }
    val array =
      if (parsed.size == featureDimension) {
        parsed.toDoubleArray()
      } else {
        DoubleArray(featureDimension) { 0.0 }
      }
    return array to gen
  }

  suspend fun saveMlState(weights: DoubleArray, generation: Int) {
    val serialized = weights.joinToString(",") { String.format(java.util.Locale.US, "%.5f", it) }
    context.hudDataStore.edit { prefs ->
      prefs[KEY_ML_WEIGHTS] = serialized
      prefs[KEY_ML_GENERATION] = generation
    }
  }

  companion object {
    private val KEY_HUD_OPACITY = floatPreferencesKey("hud_opacity")
    private val KEY_SURESHOT_SOUND = booleanPreferencesKey("sureshot_sound_enabled")
    private val KEY_ML_WEIGHTS = stringPreferencesKey("ml_online_weights")
    private val KEY_ML_GENERATION = intPreferencesKey("ml_generation_count")

    const val DEFAULT_OPACITY = 0.74f
    const val MIN_OPACITY = 0.45f
    const val MAX_OPACITY = 0.92f
  }
}
