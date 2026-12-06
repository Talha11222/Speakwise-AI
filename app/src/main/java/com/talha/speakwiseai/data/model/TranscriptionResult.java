package com.talha.speakwiseai.data.model;

import androidx.annotation.NonNull;

import java.io.Serializable;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

/**
 * Domain model representing a verified backend transcription result from `/api/v1/stt/transcribe`.
 */
public class TranscriptionResult implements Serializable {

    @NonNull
    private final String sessionId;
    @NonNull
    private final String transcript;
    private final double durationSec;
    @NonNull
    private final List<WordTimestamp> words;

    public TranscriptionResult(
            @NonNull String sessionId,
            @NonNull String transcript,
            double durationSec,
            @NonNull List<WordTimestamp> words
    ) {
        this.sessionId = sessionId;
        this.transcript = transcript;
        this.durationSec = Math.max(0.0, durationSec);
        this.words = Collections.unmodifiableList(new ArrayList<>(words));
    }

    @NonNull
    public String getSessionId() {
        return sessionId;
    }

    @NonNull
    public String getTranscript() {
        return transcript;
    }

    public double getDurationSec() {
        return durationSec;
    }

    @NonNull
    public List<WordTimestamp> getWords() {
        return words;
    }
}
