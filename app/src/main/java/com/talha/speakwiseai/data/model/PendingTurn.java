package com.talha.speakwiseai.data.model;

import androidx.annotation.NonNull;

import java.io.Serializable;

/**
 * Represents a transcribed user turn awaiting a completed Gemini AI reply.
 * Preserves the exact {@code clientTurnId} across retries and process death so the
 * backend's idempotency layer never duplicates turns or loses the user's transcript.
 */
public class PendingTurn implements Serializable {

    @NonNull
    private final String sessionId;
    @NonNull
    private final String clientTurnId;
    @NonNull
    private final String userTranscript;
    private final double durationSec;
    private final long createdAtMs;

    public PendingTurn(
            @NonNull String sessionId,
            @NonNull String clientTurnId,
            @NonNull String userTranscript,
            double durationSec,
            long createdAtMs
    ) {
        this.sessionId = sessionId;
        this.clientTurnId = clientTurnId;
        this.userTranscript = userTranscript;
        this.durationSec = Math.max(0.0, durationSec);
        this.createdAtMs = createdAtMs;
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

    public long getCreatedAtMs() {
        return createdAtMs;
    }

    @NonNull
    public String getUserMessageId() {
        return clientTurnId + "_user";
    }
}
