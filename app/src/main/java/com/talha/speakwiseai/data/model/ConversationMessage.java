package com.talha.speakwiseai.data.model;

import androidx.annotation.NonNull;

import java.io.Serializable;

/**
 * Domain model representing a single turn message (AI assistant or learner user) in a session.
 */
public class ConversationMessage implements Serializable {

    public static final String ROLE_ASSISTANT = "assistant";
    public static final String ROLE_USER = "user";

    @NonNull
    private final String messageId;
    private final int turnNumber;
    private final int sequenceIndex;
    @NonNull
    private final String role;
    @NonNull
    private final String text;
    private final double audioDurationSec;
    private final long createdAt;

    public ConversationMessage(
            @NonNull String messageId,
            int turnNumber,
            int sequenceIndex,
            @NonNull String role,
            @NonNull String text,
            double audioDurationSec,
            long createdAt
    ) {
        this.messageId = messageId;
        this.turnNumber = Math.max(0, turnNumber);
        this.sequenceIndex = Math.max(0, sequenceIndex);
        this.role = role;
        this.text = text;
        this.audioDurationSec = Math.max(0.0, audioDurationSec);
        this.createdAt = createdAt;
    }

    @NonNull
    public String getMessageId() {
        return messageId;
    }

    public int getTurnNumber() {
        return turnNumber;
    }

    public int getSequenceIndex() {
        return sequenceIndex;
    }

    @NonNull
    public String getRole() {
        return role;
    }

    public boolean isAssistant() {
        return ROLE_ASSISTANT.equalsIgnoreCase(role);
    }

    public boolean isOpeningQuestion() {
        return isAssistant() && turnNumber == 0;
    }

    @NonNull
    public String getText() {
        return text;
    }

    public double getAudioDurationSec() {
        return audioDurationSec;
    }

    public long getCreatedAt() {
        return createdAt;
    }
}
