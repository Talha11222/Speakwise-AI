package com.talha.speakwiseai.data.model;

import androidx.annotation.NonNull;

import java.io.Serializable;

/**
 * Domain model representing a word-level timestamp returned by speech-to-text transcription.
 */
public class WordTimestamp implements Serializable {

    @NonNull
    private final String word;
    private final double startSec;
    private final double endSec;

    public WordTimestamp(@NonNull String word, double startSec, double endSec) {
        this.word = word;
        this.startSec = Math.max(0.0, startSec);
        this.endSec = Math.max(this.startSec, endSec);
    }

    @NonNull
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
