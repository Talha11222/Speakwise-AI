package com.talha.speakwiseai.data.remote.api.dto;

import androidx.annotation.Nullable;

import com.google.gson.annotations.SerializedName;

/**
 * Response DTO matching FastAPI's `ConversationTurnResponse` (`POST /api/v1/conversation/turn`).
 */
public class ConversationTurnResponseDto {

    @SerializedName("session_id")
    private String sessionId;

    @SerializedName("turn_id")
    private String turnId;

    @SerializedName("turn_number")
    private int turnNumber;

    @SerializedName("turn_count")
    private int turnCount;

    @SerializedName("idempotent_replay")
    private boolean idempotentReplay;

    @SerializedName("user_message")
    private ConversationMessageDto userMessage;

    @SerializedName("ai_message")
    private ConversationMessageDto aiMessage;

    @Nullable
    public String getSessionId() {
        return sessionId;
    }

    @Nullable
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

    @Nullable
    public ConversationMessageDto getUserMessage() {
        return userMessage;
    }

    @Nullable
    public ConversationMessageDto getAiMessage() {
        return aiMessage;
    }
}
