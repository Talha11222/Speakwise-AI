package com.talha.speakwiseai.data.remote.api;

import androidx.annotation.NonNull;

import com.talha.speakwiseai.BuildConfig;

import java.util.concurrent.TimeUnit;

import okhttp3.OkHttpClient;
import okhttp3.logging.HttpLoggingInterceptor;
import retrofit2.Retrofit;
import retrofit2.converter.gson.GsonConverterFactory;

/**
 * Factory and singleton provider for {@link SpeakWiseApiService}.
 * Privacy policy: never logs request/response bodies, audio content, transcripts, or auth headers.
 */
public final class ApiClient {

    private static volatile SpeakWiseApiService instance;

    private ApiClient() {
        // Factory class
    }

    @NonNull
    public static SpeakWiseApiService getInstance() {
        if (instance == null) {
            synchronized (ApiClient.class) {
                if (instance == null) {
                    instance = createService(
                            ensureTrailingSlash(BuildConfig.BACKEND_BASE_URL),
                            new FirebaseAuthInterceptor(),
                            BuildConfig.DEBUG
                    );
                }
            }
        }
        return instance;
    }

    @NonNull
    public static SpeakWiseApiService createService(
            @NonNull String baseUrl,
            @NonNull FirebaseAuthInterceptor authInterceptor,
            boolean enableBasicDebugLineLog
    ) {
        OkHttpClient.Builder okHttpBuilder = new OkHttpClient.Builder()
                .connectTimeout(12, TimeUnit.SECONDS)
                .readTimeout(35, TimeUnit.SECONDS)
                .writeTimeout(30, TimeUnit.SECONDS)
                .addInterceptor(authInterceptor);

        if (enableBasicDebugLineLog) {
            // Level.BASIC logs ONLY HTTP method, URL path, status code, and latency —
            // never headers, tokens, audio bytes, or user transcripts.
            HttpLoggingInterceptor basicLogger = new HttpLoggingInterceptor();
            basicLogger.redactHeader("Authorization");
            basicLogger.setLevel(HttpLoggingInterceptor.Level.BASIC);
            okHttpBuilder.addInterceptor(basicLogger);
        }

        Retrofit retrofit = new Retrofit.Builder()
                .baseUrl(ensureTrailingSlash(baseUrl))
                .client(okHttpBuilder.build())
                .addConverterFactory(GsonConverterFactory.create())
                .build();

        return retrofit.create(SpeakWiseApiService.class);
    }

    @NonNull
    private static String ensureTrailingSlash(@NonNull String rawUrl) {
        String trimmed = rawUrl.trim();
        return trimmed.endsWith("/") ? trimmed : trimmed + "/";
    }
}
