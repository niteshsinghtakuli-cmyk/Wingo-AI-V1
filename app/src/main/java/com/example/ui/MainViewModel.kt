package com.example.ui

import androidx.lifecycle.ViewModel
import androidx.lifecycle.ViewModelProvider
import androidx.lifecycle.viewModelScope
import com.example.data.WinGoSyncRepository
import com.example.data.local.HudPreferences
import com.example.model.WinGoLiveState
import kotlinx.coroutines.flow.SharingStarted
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.stateIn
import kotlinx.coroutines.launch

class MainViewModel(
  private val repository: WinGoSyncRepository,
  private val hudPreferences: HudPreferences,
) : ViewModel() {

  val liveState: StateFlow<WinGoLiveState> = repository.liveState

  val hudOpacity: StateFlow<Float> =
    hudPreferences.hudOpacity.stateIn(
      scope = viewModelScope,
      started = SharingStarted.WhileSubscribed(5_000),
      initialValue = HudPreferences.DEFAULT_OPACITY,
    )

  val sureshotSoundEnabled: StateFlow<Boolean> =
    hudPreferences.sureshotSoundEnabled.stateIn(
      scope = viewModelScope,
      started = SharingStarted.WhileSubscribed(5_000),
      initialValue = true,
    )

  fun refreshFeed() {
    repository.requestManualRefresh()
  }

  fun updateHudOpacity(opacity: Float) {
    viewModelScope.launch { hudPreferences.setHudOpacity(opacity) }
  }

  fun toggleSureshotSound(enabled: Boolean) {
    viewModelScope.launch { hudPreferences.setSureshotSoundEnabled(enabled) }
  }

  fun clearHistory() {
    repository.clearPredictionHistory()
  }

  class Factory(
    private val repository: WinGoSyncRepository,
    private val hudPreferences: HudPreferences,
  ) : ViewModelProvider.Factory {
    @Suppress("UNCHECKED_CAST")
    override fun <T : ViewModel> create(modelClass: Class<T>): T {
      if (modelClass.isAssignableFrom(MainViewModel::class.java)) {
        return MainViewModel(repository, hudPreferences) as T
      }
      throw IllegalArgumentException("Unknown ViewModel class: ${modelClass.name}")
    }
  }
}
