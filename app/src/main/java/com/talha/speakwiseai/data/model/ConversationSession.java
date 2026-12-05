package com.talha.speakwiseai.data.model;

import androidx.annotation.NonNull;

import java.io.Serializable;

/**
 * Domain model representing an active or completed speaking conversation session.
 */
public class ConversationSession implements Serializable {

    @NonNull
    private final String sessionId;
    @NonNull
    private final String topicId;
    @NonNull
    private final String topicTitle;
    @NonNull
    private final String topicCategory;
    @NonNull
    private final LearningTier learningTier;
    @NonNull
    private final String status;
    private final int turnCount;
    @NonNull
    private final String lastMessagePreview;
    private final long startedAt;
    private final long updatedAt;
    private final long endedAt;

    public ConversationSession(
            @NonNull String sessionId,
            @NonNull String topicId,
            @NonNull String topicTitle,
            @NonNull String topicCategory,
            @NonNull LearningTier learningTier,
            @NonNull String status,
            int turnCount,
            @NonNull String lastMessagePreview,
            long startedAt,
            long updatedAt,
            long endedAt
    ) {
        this.sessionId = sessionId;
        this.topicId = topicId;
        this.topicTitle = topicTitle;
        this.topicCategory = topicCategory;
        this.learningTier = learningTier;
        this.status = status;
        this.turnCount = Math.max(0, turnCount);
        this.lastMessagePreview = lastMessagePreview;
        this.startedAt = startedAt;
        this.updatedAt = updatedAt;
        this.endedAt = endedAt;
    }

    @NonNull
    public String getSessionId() {
        return sessionId;
    }

    @NonNull
    public String getTopicId() {
        return topicId;
    }

    @NonNull
    public String getTopicTitle() {
        return topicTitle;
    }

    @NonNull
    public String getTopicCategory() {
        return topicCategory;
    }

    @NonNull
    public LearningTier getLearningTier() {
        return learningTier;
    }

    @NonNull
    public String getStatus() {
        return status;
    }

    public boolean isActive() {
        return "ACTIVE".equalsIgnoreCase(status);
    }

    public int getTurnCount() {
        return turnCount;
    }

    @NonNull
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
