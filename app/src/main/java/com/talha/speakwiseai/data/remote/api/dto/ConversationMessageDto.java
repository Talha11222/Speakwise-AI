package com.talha.speakwiseai.data.remote.api.dto;

import androidx.annotation.Nullable;

import com.google.gson.annotations.SerializedName;

/**
 * DTO matching FastAPI's `ConversationMessageSchema`.
 */
public class ConversationMessageDto {

    @SerializedName("message_id")
    private String messageId;

    @SerializedName("turn_number")
    private int turnNumber;

    @SerializedName("sequence_index")
    private int sequenceIndex;

    @SerializedName("role")
    private String role;

    @SerializedName("text")
    private String text;

    @SerializedName("audio_duration_sec")
    private double audioDurationSec;

    @SerializedName("created_at")
    private long createdAt;

    @Nullable
    public String getMessageId() {
        return messageId;
    }

    public int getTurnNumber() {
        return turnNumber;
    }

    public int getSequenceIndex() {
        return sequenceIndex;
    }

    @Nullable
    public String getRole() {
        return role;
    }

    @Nullable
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
