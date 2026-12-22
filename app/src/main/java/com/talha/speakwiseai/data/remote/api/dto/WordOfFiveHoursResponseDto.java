package com.talha.speakwiseai.data.remote.api.dto;

import androidx.annotation.NonNull;
import androidx.annotation.Nullable;

import com.google.gson.annotations.SerializedName;

import java.util.Collections;
import java.util.List;

/**
 * Response DTO matching FastAPI's `WordOfFiveHoursResponseSchema`.
 */
public class WordOfFiveHoursResponseDto {

    @SerializedName("slot_id")
    private String slotId;

    @SerializedName("word")
    private String word;

    @SerializedName("phonetic")
    private String phonetic;

    @SerializedName("part_of_speech")
    private String partOfSpeech;

    @SerializedName("definition")
    private String definition;

    @SerializedName("example")
    private String example;

    @SerializedName("window_hours")
    private int windowHours;

    @SerializedName("next_word_at")
    private long nextWordAt;

    @SerializedName("seconds_until_next")
    private int secondsUntilNext;

    @SerializedName("acknowledged")
    private boolean acknowledged;

    @SerializedName("source")
    private String source;

    @SerializedName("learnt_words_count")
    private int learntWordsCount;

    @SerializedName("learnt_words")
    private List<LearntWordDto> learntWords;

    @Nullable
    public String getSlotId() {
        return slotId;
    }

    @NonNull
    public String getWord() {
        return word != null ? word : "";
    }

    @Nullable
    public String getPhonetic() {
        return phonetic;
    }

    @NonNull
    public String getPartOfSpeech() {
        return partOfSpeech != null ? partOfSpeech : "";
    }

    @NonNull
    public String getDefinition() {
        return definition != null ? definition : "";
    }

    @NonNull
    public String getExample() {
        return example != null ? example : "";
    }

    public int getWindowHours() {
        return windowHours > 0 ? windowHours : 5;
    }

    public long getNextWordAt() {
        return nextWordAt;
    }

    public int getSecondsUntilNext() {
        return Math.max(0, secondsUntilNext);
    }

    public boolean isAcknowledged() {
        return acknowledged;
    }

    @Nullable
    public String getSource() {
        return source;
    }

    public int getLearntWordsCount() {
        return Math.max(0, learntWordsCount);
    }

    @NonNull
    public List<LearntWordDto> getLearntWords() {
        return learntWords != null
                ? Collections.unmodifiableList(learntWords)
                : Collections.emptyList();
    }
}
