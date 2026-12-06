package com.talha.speakwiseai.data.remote.api.dto;

import androidx.annotation.Nullable;

import com.google.gson.annotations.SerializedName;

import java.util.List;

/**
 * DTO matching FastAPI's `TranscribeResponse` (`POST /api/v1/stt/transcribe`).
 */
public class TranscribeResponseDto {

    @SerializedName("session_id")
    private String sessionId;

    @SerializedName("transcript")
    private String transcript;

    @SerializedName("duration_sec")
    private double durationSec;

    @SerializedName("words")
    private List<WordTimestampDto> words;

    @Nullable
    public String getSessionId() {
        return sessionId;
    }

    @Nullable
    public String getTranscript() {
        return transcript;
    }

    public double getDurationSec() {
        return durationSec;
    }

    @Nullable
    public List<WordTimestampDto> getWords() {
        return words;
    }
}
