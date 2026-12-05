package com.talha.speakwiseai.data.remote.api;

import com.talha.speakwiseai.data.remote.api.dto.HealthResponseDto;
import com.talha.speakwiseai.data.remote.api.dto.StartSessionRequestDto;
import com.talha.speakwiseai.data.remote.api.dto.StartSessionResponseDto;
import com.talha.speakwiseai.data.remote.api.dto.TopicsResponseDto;

import retrofit2.Call;
import retrofit2.http.Body;
import retrofit2.http.GET;
import retrofit2.http.POST;

/**
 * Retrofit contract for the SpeakWise AI FastAPI backend (Checkpoints 2B.1 – 2B.2).
 */
public interface SpeakWiseApiService {

    @GET("api/v1/health")
    Call<HealthResponseDto> getHealth();

    @GET("api/v1/topics")
    Call<TopicsResponseDto> getTopics();

    @POST("api/v1/conversation/session/start")
    Call<StartSessionResponseDto> startSession(@Body StartSessionRequestDto request);
}
