package com.example.data.network

import java.util.concurrent.TimeUnit
import okhttp3.OkHttpClient
import okhttp3.ResponseBody
import retrofit2.Response
import retrofit2.Retrofit
import retrofit2.http.GET
import retrofit2.http.Headers
import retrofit2.http.Query

interface WinGoApiService {
  @Headers(
    "Accept: application/json, text/plain, */*",
    "Cache-Control: no-cache, no-store, must-revalidate",
    "Pragma: no-cache",
    "User-Agent: Mozilla/5.0 (Linux; Android 14) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Mobile Safari/537.36",
  )
  @GET("WinGo/WinGo_1M/GetHistoryIssuePage.json")
  suspend fun fetchHistoryIssuePage(
    @Query("ts") timestampMs: Long = System.currentTimeMillis()
  ): Response<ResponseBody>

  companion object {
    const val BASE_URL = "https://draw.ar-lottery01.com/"

    fun create(): WinGoApiService {
      val okHttpClient =
        OkHttpClient.Builder()
          .connectTimeout(10, TimeUnit.SECONDS)
          .readTimeout(10, TimeUnit.SECONDS)
          .writeTimeout(10, TimeUnit.SECONDS)
          .retryOnConnectionFailure(true)
          .build()

      return Retrofit.Builder()
        .baseUrl(BASE_URL)
        .client(okHttpClient)
        .build()
        .create(WinGoApiService::class.java)
    }
  }
}
