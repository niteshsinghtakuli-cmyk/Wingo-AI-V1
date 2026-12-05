package com.example

import android.app.Application
import com.example.data.WinGoSyncRepository
import com.example.data.local.HudPreferences
import com.example.data.local.WinGoDatabase
import com.example.data.network.WinGoApiService
import com.example.domain.BigSmallPredictionEngine

class WinGoPulseApp : Application() {

  val database: WinGoDatabase by lazy { WinGoDatabase.getInstance(this) }
  val apiService: WinGoApiService by lazy { WinGoApiService.create() }
  val hudPreferences: HudPreferences by lazy { HudPreferences(this) }
  val predictionEngine: BigSmallPredictionEngine by lazy { BigSmallPredictionEngine() }
  val syncRepository: WinGoSyncRepository by lazy {
    WinGoSyncRepository(
      apiService = apiService,
      dao = database.winGoDao(),
      predictionEngine = predictionEngine,
    )
  }
}
