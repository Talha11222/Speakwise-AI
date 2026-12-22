package com.talha.speakwiseai.data.remote.api.dto;

import androidx.annotation.Nullable;

import com.google.gson.annotations.SerializedName;

/**
 * Request DTO matching FastAPI's `AcknowledgeWordRequestSchema`.
 */
public class AcknowledgeWordRequestDto {

    @SerializedName("slot_id")
    @Nullable
    private final String slotId;

    @SerializedName("word")
    @Nullable
    private final String word;

    public AcknowledgeWordRequestDto(@Nullable String slotId, @Nullable String word) {
        this.slotId = slotId;
        this.word = word;
    }
}
