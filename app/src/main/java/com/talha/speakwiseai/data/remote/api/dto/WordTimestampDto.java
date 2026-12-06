package com.talha.speakwiseai.data.remote.api.dto;

import androidx.annotation.Nullable;

import com.google.gson.annotations.SerializedName;

/**
 * DTO matching FastAPI's `WordTimestampSchema`.
 */
public class WordTimestampDto {

    @SerializedName("word")
    private String word;

    @SerializedName("start_sec")
    private double startSec;

    @SerializedName("end_sec")
    private double endSec;

    @Nullable
    public String getWord() {
        return word;
    }

    public double getStartSec() {
        return startSec;
    }

    public double getEndSec() {
        return endSec;
    }
}
