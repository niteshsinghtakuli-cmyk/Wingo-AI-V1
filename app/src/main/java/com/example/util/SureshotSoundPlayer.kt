package com.example.util

import android.media.AudioManager
import android.media.ToneGenerator
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch

/**
 * Plays a distinct, non-intrusive dual-tone Sureshot chime when a new Sureshot prediction
 * is emitted (never plays on SKIP rounds).
 */
class SureshotSoundPlayer {

  private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)

  fun playSureshotChime() {
    scope.launch {
      runCatching {
        val toneGen = ToneGenerator(AudioManager.STREAM_NOTIFICATION, 85)
        try {
          toneGen.startTone(ToneGenerator.TONE_PROP_BEEP, 130)
          delay(155L)
          toneGen.startTone(ToneGenerator.TONE_PROP_ACK, 210)
          delay(240L)
        } finally {
          toneGen.release()
        }
      }
    }
  }
}
