package com.example.data.local

import android.content.Context
import androidx.room.Database
import androidx.room.Room
import androidx.room.RoomDatabase

@Database(
  entities = [PredictionEntity::class, DrawCacheEntity::class],
  version = 1,
  exportSchema = false,
)
abstract class WinGoDatabase : RoomDatabase() {
  abstract fun winGoDao(): WinGoDao

  companion object {
    @Volatile private var instance: WinGoDatabase? = null

    fun getInstance(context: Context): WinGoDatabase =
      instance
        ?: synchronized(this) {
          instance
            ?: Room.databaseBuilder(
                context.applicationContext,
                WinGoDatabase::class.java,
                "wingo_pulse.db",
              )
              .fallbackToDestructiveMigration(dropAllTables = true)
              .build()
              .also { instance = it }
        }
  }
}
