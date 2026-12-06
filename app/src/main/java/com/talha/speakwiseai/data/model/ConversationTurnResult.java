package com.talha.speakwiseai.data.model;

import androidx.annotation.NonNull;

import java.io.Serializable;

/**
 * Domain model representing a completed turn returned by `POST /api/v1/conversation/turn`.
 */
public class ConversationTurnResult implements Serializable {

    @NonNull
    private final String sessionId;
    @NonNull
    private final String turnId;
    private final int turnNumber;
    private final int turnCount;
    private final boolean idempotentReplay;
    @NonNull
    private final ConversationMessage userMessage;
    @NonNull
    private final ConversationMessage aiMessage;

    public ConversationTurnResult(
            @NonNull String sessionId,
            @NonNull String turnId,
            int turnNumber,
            int turnCount,
            boolean idempotentReplay,
            @NonNull ConversationMessage userMessage,
            @NonNull ConversationMessage aiMessage
    ) {
        this.sessionId = sessionId;
        this.turnId = turnId;
        this.turnNumber = Math.max(1, turnNumber);
        this.turnCount = Math.max(this.turnNumber, turnCount);
        this.idempotentReplay = idempotentReplay;
        this.userMessage = userMessage;
        this.aiMessage = aiMessage;
    }

    @NonNull
    public String getSessionId() {
        return sessionId;
    }

    @NonNull
    public String getTurnId() {
        return turnId;
    }

    public int getTurnNumber() {
        return turnNumber;
    }

    public int getTurnCount() {
        return turnCount;
    }

    public boolean isIdempotentReplay() {
        return idempotentReplay;
    }

    @NonNull
    public ConversationMessage getUserMessage() {
        return userMessage;
    }

    @NonNull
    public ConversationMessage getAiMessage() {
        return aiMessage;
    }
}
