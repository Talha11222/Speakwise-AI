package com.talha.speakwiseai.data.remote.api.dto;

import androidx.annotation.Nullable;

import com.google.gson.annotations.SerializedName;

/**
 * DTO matching FastAPI's `StartSessionResponse` (`201 Created`).
 */
public class StartSessionResponseDto {

    @SerializedName("session")
    private SessionSummaryDto session;

    @SerializedName("opening_message")
    private ConversationMessageDto openingMessage;

    @Nullable
    public SessionSummaryDto getSession() {
        return session;
    }

    @Nullable
    public ConversationMessageDto getOpeningMessage() {
        return openingMessage;
    }
}
