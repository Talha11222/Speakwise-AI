package com.talha.speakwiseai.data.remote.api.dto;

import androidx.annotation.Nullable;

import com.google.gson.annotations.SerializedName;

/**
 * DTO matching FastAPI's `SessionSummarySchema`.
 */
public class SessionSummaryDto {

    @SerializedName("session_id")
    private String sessionId;

    @SerializedName("topic_id")
    private String topicId;

    @SerializedName("topic_title")
    private String topicTitle;

    @SerializedName("topic_category")
    private String topicCategory;

    @SerializedName("learning_tier")
    private String learningTier;

    @SerializedName("status")
    private String status;

    @SerializedName("turn_count")
    private int turnCount;

    @SerializedName("last_message_preview")
    private String lastMessagePreview;

    @SerializedName("started_at")
    private long startedAt;

    @SerializedName("updated_at")
    private long updatedAt;

    @SerializedName("ended_at")
    private long endedAt;

    @Nullable
    public String getSessionId() {
        return sessionId;
    }

    @Nullable
    public String getTopicId() {
        return topicId;
    }

    @Nullable
    public String getTopicTitle() {
        return topicTitle;
    }

    @Nullable
    public String getTopicCategory() {
        return topicCategory;
    }

    @Nullable
    public String getLearningTier() {
        return learningTier;
    }

    @Nullable
    public String getStatus() {
        return status;
    }

    public int getTurnCount() {
        return turnCount;
    }

    @Nullable
    public String getLastMessagePreview() {
        return lastMessagePreview;
    }

    public long getStartedAt() {
        return startedAt;
    }

    public long getUpdatedAt() {
        return updatedAt;
    }

    public long getEndedAt() {
        return endedAt;
    }
}
