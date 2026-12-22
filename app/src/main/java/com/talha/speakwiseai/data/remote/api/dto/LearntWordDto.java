package com.talha.speakwiseai.data.remote.api.dto;

import androidx.annotation.NonNull;
import androidx.annotation.Nullable;

import com.google.gson.annotations.SerializedName;

/**
 * DTO matching FastAPI's `LearntWordSchema`.
 */
public class LearntWordDto {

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

    @SerializedName("learned_at")
    private long learnedAt;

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

    public long getLearnedAt() {
        return learnedAt;
    }
}
