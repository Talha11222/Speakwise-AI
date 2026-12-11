package com.talha.speakwiseai.data.remote.api.dto;

import androidx.annotation.Nullable;

import com.google.gson.annotations.SerializedName;

/**
 * Response DTO matching FastAPI's `AssessmentStatusResponse`
 * (`GET /api/v1/assessment/session/{session_id}/status`).
 */
public class AssessmentStatusResponseDto {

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

    @SerializedName("requested_at")
    private long requestedAt;

    @SerializedName("started_at")
    private long startedAt;

    @SerializedName("completed_at")
    private long completedAt;

    @SerializedName("updated_at")
    private long updatedAt;

    @SerializedName("last_error_code")
    private String lastErrorCode;

    @SerializedName("last_error_at")
    private long lastErrorAt;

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

    public long getRequestedAt() {
        return requestedAt;
    }

    public long getStartedAt() {
        return startedAt;
    }

    public long getCompletedAt() {
        return completedAt;
    }

    public long getUpdatedAt() {
        return updatedAt;
    }

    @Nullable
    public String getLastErrorCode() {
        return lastErrorCode;
    }

    public long getLastErrorAt() {
        return lastErrorAt;
    }
}
