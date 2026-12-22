package com.talha.speakwiseai.data.remote.api.dto;

import androidx.annotation.NonNull;
import androidx.annotation.Nullable;

import com.google.gson.annotations.SerializedName;

import java.util.Collections;
import java.util.List;

/**
 * Response DTO matching FastAPI's `SpeakingDrillEvaluationResponseSchema`
 * (`POST /api/v1/assessment/exercises/evaluate-speaking`).
 */
public class SpeakingDrillEvaluationResponseDto {

    @SerializedName("exercise_id")
    private String exerciseId;

    @SerializedName("target_dimension")
    private String targetDimension;

    @SerializedName("transcript")
    private String transcript;

    @SerializedName("word_count")
    private int wordCount;

    @SerializedName("passed")
    private boolean passed;

    @SerializedName("score")
    private double score;

    @SerializedName("targets_hit")
    private List<String> targetsHit;

    @SerializedName("targets_missed")
    private List<String> targetsMissed;

    @SerializedName("feedback")
    private String feedback;

    @Nullable
    public String getExerciseId() {
        return exerciseId;
    }

    @Nullable
    public String getTargetDimension() {
        return targetDimension;
    }

    @NonNull
    public String getTranscript() {
        return transcript != null ? transcript : "";
    }

    public int getWordCount() {
        return wordCount;
    }

    public boolean isPassed() {
        return passed;
    }

    public double getScore() {
        return score;
    }

    @NonNull
    public List<String> getTargetsHit() {
        return targetsHit != null ? Collections.unmodifiableList(targetsHit) : Collections.emptyList();
    }

    @NonNull
    public List<String> getTargetsMissed() {
        return targetsMissed != null
                ? Collections.unmodifiableList(targetsMissed)
                : Collections.emptyList();
    }

    @NonNull
    public String getFeedback() {
        return feedback != null ? feedback : "";
    }
}
