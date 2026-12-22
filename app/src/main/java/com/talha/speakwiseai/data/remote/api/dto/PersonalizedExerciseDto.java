package com.talha.speakwiseai.data.remote.api.dto;

import androidx.annotation.NonNull;
import androidx.annotation.Nullable;

import com.google.gson.annotations.SerializedName;

import java.util.Collections;
import java.util.List;

/**
 * DTO matching FastAPI's `PersonalizedExerciseSchema`.
 */
public class PersonalizedExerciseDto {

    @SerializedName("exercise_id")
    private String exerciseId;

    @SerializedName("target_dimension")
    private String targetDimension;

    @SerializedName("exercise_type")
    private String exerciseType;

    @SerializedName("title")
    private String title;

    @SerializedName("focus_reason")
    private String focusReason;

    @SerializedName("instruction")
    private String instruction;

    @SerializedName("prompt")
    private String prompt;

    @SerializedName("options")
    private List<String> options;

    @SerializedName("correct_option_index")
    private Integer correctOptionIndex;

    @SerializedName("explanation")
    private String explanation;

    @SerializedName("practice_targets")
    private List<String> practiceTargets;

    @SerializedName("min_words")
    private Integer minWords;

    @Nullable
    public String getExerciseId() {
        return exerciseId;
    }

    @Nullable
    public String getTargetDimension() {
        return targetDimension;
    }

    @Nullable
    public String getExerciseType() {
        return exerciseType;
    }

    @Nullable
    public String getTitle() {
        return title;
    }

    @Nullable
    public String getFocusReason() {
        return focusReason;
    }

    @Nullable
    public String getInstruction() {
        return instruction;
    }

    @Nullable
    public String getPrompt() {
        return prompt;
    }

    @NonNull
    public List<String> getOptions() {
        return options != null ? Collections.unmodifiableList(options) : Collections.emptyList();
    }

    @Nullable
    public Integer getCorrectOptionIndex() {
        return correctOptionIndex;
    }

    @Nullable
    public String getExplanation() {
        return explanation;
    }

    @NonNull
    public List<String> getPracticeTargets() {
        return practiceTargets != null
                ? Collections.unmodifiableList(practiceTargets)
                : Collections.emptyList();
    }

    public int getMinWords() {
        return minWords != null && minWords > 0 ? minWords : 8;
    }
}
