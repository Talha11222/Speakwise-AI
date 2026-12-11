package com.talha.speakwiseai.data.remote.api.dto;

import androidx.annotation.Nullable;

import com.google.gson.annotations.SerializedName;

/**
 * Response DTO matching FastAPI's `AssessmentTriggerResponse`
 * (`POST /api/v1/assessment/session/{session_id}`).
 */
public class AssessmentTriggerResponseDto {

    @SerializedName("assessment_id")
    private String assessmentId;

    @SerializedName("session_id")
    private String sessionId;

    @SerializedName("status")
    private String status;

    @SerializedName("progress_stage")
    private String progressStage;

    @SerializedName("attempt_count")
    private int attemptCount;

    @SerializedName("idempotent_replay")
    private boolean idempotentReplay;

    @SerializedName("requested_at")
    private long requestedAt;

    @SerializedName("updated_at")
    private long updatedAt;

    @Nullable
    public String getAssessmentId() {
        return assessmentId;
    }

    @Nullable
    public String getSessionId() {
        return sessionId;
    }

    @Nullable
    public String getStatus() {
        return status;
    }

    @Nullable
    public String getProgressStage() {
        return progressStage;
    }

    public int getAttemptCount() {
        return attemptCount;
    }

    public boolean isIdempotentReplay() {
        return idempotentReplay;
    }

    public long getRequestedAt() {
        return requestedAt;
    }

    public long getUpdatedAt() {
        return updatedAt;
    }
}
