package com.talha.speakwiseai.data.remote.api.dto;

import androidx.annotation.NonNull;

import com.google.gson.annotations.SerializedName;

/**
 * Request body DTO for `POST /api/v1/conversation/turn`.
 * Never includes a client-supplied UID; backend derives UID strictly from the verified token.
 */
public class ConversationTurnRequestDto {

    @SerializedName("session_id")
    private final String sessionId;

    @SerializedName("client_turn_id")
    private final String clientTurnId;

    @SerializedName("user_transcript")
    private final String userTranscript;

    @SerializedName("duration_sec")
    private final double durationSec;

    public ConversationTurnRequestDto(
            @NonNull String sessionId,
            @NonNull String clientTurnId,
            @NonNull String userTranscript,
            double durationSec
    ) {
        this.sessionId = sessionId;
        this.clientTurnId = clientTurnId;
        this.userTranscript = userTranscript;
        this.durationSec = Math.max(0.0, durationSec);
    }

    @NonNull
    public String getSessionId() {
        return sessionId;
    }

    @NonNull
    public String getClientTurnId() {
        return clientTurnId;
    }

    @NonNull
    public String getUserTranscript() {
        return userTranscript;
    }

    public double getDurationSec() {
        return durationSec;
    }
}
