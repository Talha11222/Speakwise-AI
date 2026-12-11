package com.talha.speakwiseai.data.remote.api;

import androidx.annotation.Nullable;

import com.talha.speakwiseai.data.remote.api.dto.AssessmentReportResponseDto;
import com.talha.speakwiseai.data.remote.api.dto.AssessmentStatusResponseDto;
import com.talha.speakwiseai.data.remote.api.dto.AssessmentTriggerResponseDto;
import com.talha.speakwiseai.data.remote.api.dto.ConversationTurnRequestDto;
import com.talha.speakwiseai.data.remote.api.dto.ConversationTurnResponseDto;
import com.talha.speakwiseai.data.remote.api.dto.EndSessionResponseDto;
import com.talha.speakwiseai.data.remote.api.dto.HealthResponseDto;
import com.talha.speakwiseai.data.remote.api.dto.StartSessionRequestDto;
import com.talha.speakwiseai.data.remote.api.dto.StartSessionResponseDto;
import com.talha.speakwiseai.data.remote.api.dto.TopicsResponseDto;
import com.talha.speakwiseai.data.remote.api.dto.TranscribeResponseDto;

import okhttp3.MultipartBody;
import okhttp3.RequestBody;
import retrofit2.Call;
import retrofit2.http.Body;
import retrofit2.http.GET;
import retrofit2.http.Multipart;
import retrofit2.http.POST;
import retrofit2.http.Part;
import retrofit2.http.Path;

/**
 * Retrofit contract for the SpeakWise AI FastAPI backend (Checkpoints 2B.1 – 2B.5.1).
 */
public interface SpeakWiseApiService {

    @GET("api/v1/health")
    Call<HealthResponseDto> getHealth();

    @GET("api/v1/topics")
    Call<TopicsResponseDto> getTopics();

    @POST("api/v1/conversation/session/start")
    Call<StartSessionResponseDto> startSession(@Body StartSessionRequestDto request);

    @Multipart
    @POST("api/v1/stt/transcribe")
    Call<TranscribeResponseDto> transcribeAudio(
            @Part("session_id") RequestBody sessionId,
            @Part("client_turn_id") @Nullable RequestBody clientTurnId,
            @Part MultipartBody.Part audioFile
    );

    @POST("api/v1/conversation/turn")
    Call<ConversationTurnResponseDto> submitConversationTurn(
            @Body ConversationTurnRequestDto request
    );

    @POST("api/v1/conversation/session/{sessionId}/end")
    Call<EndSessionResponseDto> endSession(@Path("sessionId") String sessionId);

    @POST("api/v1/assessment/session/{sessionId}")
    Call<AssessmentTriggerResponseDto> requestSessionAssessment(
            @Path("sessionId") String sessionId
    );

    @GET("api/v1/assessment/session/{sessionId}/status")
    Call<AssessmentStatusResponseDto> getAssessmentStatus(
            @Path("sessionId") String sessionId
    );

    @GET("api/v1/assessment/session/{sessionId}")
    Call<AssessmentReportResponseDto> getAssessmentReport(
            @Path("sessionId") String sessionId
    );
}
