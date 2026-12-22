package com.talha.speakwiseai.data.remote.api.dto;

import androidx.annotation.NonNull;
import androidx.annotation.Nullable;

import com.google.gson.annotations.SerializedName;

import java.util.Collections;
import java.util.List;

/**
 * Response DTO matching FastAPI's `PersonalizedExercisePlanResponseSchema`
 * (`GET /api/v1/assessment/session/{session_id}/exercises`).
 */
public class PersonalizedExercisePlanResponseDto {

    @SerializedName("session_id")
    private String sessionId;

    @SerializedName("overall_score")
    private Double overallScore;

    @SerializedName("learning_tier_recommendation")
    private String learningTierRecommendation;

    @SerializedName("primary_focus_dimension")
    private String primaryFocusDimension;

    @SerializedName("secondary_focus_dimension")
    private String secondaryFocusDimension;

    @SerializedName("plan_summary")
    private String planSummary;

    @SerializedName("exercises")
    private List<PersonalizedExerciseDto> exercises;

    @Nullable
    public String getSessionId() {
        return sessionId;
    }

    @Nullable
    public Double getOverallScore() {
        return overallScore;
    }

    @Nullable
    public String getLearningTierRecommendation() {
        return learningTierRecommendation;
    }

    @Nullable
    public String getPrimaryFocusDimension() {
        return primaryFocusDimension;
    }

    @Nullable
    public String getSecondaryFocusDimension() {
        return secondaryFocusDimension;
    }

    @Nullable
    public String getPlanSummary() {
        return planSummary;
    }

    @NonNull
    public List<PersonalizedExerciseDto> getExercises() {
        return exercises != null
                ? Collections.unmodifiableList(exercises)
                : Collections.emptyList();
    }
}
