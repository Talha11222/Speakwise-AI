package com.talha.speakwiseai.data.remote.api.dto;

import androidx.annotation.Nullable;

import com.google.gson.annotations.SerializedName;

/**
 * Response DTO matching FastAPI's `EndSessionResponse`
 * (`POST /api/v1/conversation/session/{session_id}/end`).
 */
public class EndSessionResponseDto {

    @SerializedName("session")
    private SessionSummaryDto session;

    @Nullable
    public SessionSummaryDto getSession() {
        return session;
    }
}
