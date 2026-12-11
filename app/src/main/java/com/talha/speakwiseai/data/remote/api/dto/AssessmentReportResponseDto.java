package com.talha.speakwiseai.data.remote.api.dto;

import androidx.annotation.NonNull;
import androidx.annotation.Nullable;

import com.google.gson.annotations.SerializedName;

import java.util.Collections;
import java.util.List;
import java.util.Map;

/**
 * Response DTO matching FastAPI's `AssessmentReportResponse`
 * (`GET /api/v1/assessment/session/{session_id}`).
 * Aggregate fields (`overall_score`, `overall_confidence`, `learning_tier_recommendation`)
 * remain nullable and are never defaulted to zero or fabricated values.
 */
public class AssessmentReportResponseDto {

    @SerializedName("assessment_id")
    private String assessmentId;

    @SerializedName("session_id")
    private String sessionId;

    @SerializedName("status")
    private String status;

    @SerializedName("schema_version")
    private String schemaVersion;

    @SerializedName("rubric_version")
    private String rubricVersion;

    @SerializedName("pipeline_version")
    private String pipelineVersion;

    @SerializedName("evaluated_turn_count")
    private int evaluatedTurnCount;

    @SerializedName("overall_score")
    private Double overallScore;

    @SerializedName("overall_confidence")
    private Double overallConfidence;

    @SerializedName("learning_tier_recommendation")
    private String learningTierRecommendation;

    @SerializedName("dimension_results")
    private Map<String, DimensionResultDto> dimensionResults;

    @SerializedName("strengths")
    private List<String> strengths;

    @SerializedName("areas_to_improve")
    private List<String> areasToImprove;

    @SerializedName("model_versions")
    private Map<String, String> modelVersions;

    @SerializedName("requested_at")
    private long requestedAt;

    @SerializedName("started_at")
    private long startedAt;

    @SerializedName("completed_at")
    private long completedAt;

    @SerializedName("updated_at")
    private long updatedAt;

    @Nullable
    public String getAssessmentId() {
        return assessmentId;
    }

    @Nullable
    public String getSessionId() {
        return sessionId;
    }

    @Nullable
    public String getStatus() {
        return status;
    }

    @Nullable
    public String getSchemaVersion() {
        return schemaVersion;
    }

    @Nullable
    public String getRubricVersion() {
        return rubricVersion;
    }

    @Nullable
    public String getPipelineVersion() {
        return pipelineVersion;
    }

    public int getEvaluatedTurnCount() {
        return evaluatedTurnCount;
    }

    @Nullable
    public Double getOverallScore() {
        return overallScore;
    }

    @Nullable
    public Double getOverallConfidence() {
        return overallConfidence;
    }

    @Nullable
    public String getLearningTierRecommendation() {
        return learningTierRecommendation;
    }

    @NonNull
    public Map<String, DimensionResultDto> getDimensionResults() {
        return dimensionResults != null
                ? Collections.unmodifiableMap(dimensionResults)
                : Collections.emptyMap();
    }

    @Nullable
    public DimensionResultDto getDimension(@NonNull String key) {
        return dimensionResults != null ? dimensionResults.get(key) : null;
    }

    @NonNull
    public List<String> getStrengths() {
        return strengths != null ? Collections.unmodifiableList(strengths) : Collections.emptyList();
    }

    @NonNull
    public List<String> getAreasToImprove() {
        return areasToImprove != null
                ? Collections.unmodifiableList(areasToImprove)
                : Collections.emptyList();
    }

    @NonNull
    public Map<String, String> getModelVersions() {
        return modelVersions != null
                ? Collections.unmodifiableMap(modelVersions)
                : Collections.emptyMap();
    }

    public long getRequestedAt() {
        return requestedAt;
    }

    public long getStartedAt() {
        return startedAt;
    }

    public long getCompletedAt() {
        return completedAt;
    }

    public long getUpdatedAt() {
        return updatedAt;
    }
}
