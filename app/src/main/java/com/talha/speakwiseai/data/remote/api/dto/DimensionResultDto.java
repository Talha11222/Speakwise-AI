package com.talha.speakwiseai.data.remote.api.dto;

import androidx.annotation.NonNull;
import androidx.annotation.Nullable;

import com.google.gson.annotations.SerializedName;

import java.util.Collections;
import java.util.List;

/**
 * Response DTO matching FastAPI's `DimensionResultSchema`.
 * Uses boxed {@link Double} for `score` and `confidence` so unavailable
 * dimensions remain strictly null rather than silently defaulting to zero.
 */
public class DimensionResultDto {

    @SerializedName("score")
    private Double score;

    @SerializedName("confidence")
    private Double confidence;

    @SerializedName("status")
    private String status;

    @SerializedName("evidence_summary")
    private String evidenceSummary;

    @SerializedName("strengths")
    private List<String> strengths;

    @SerializedName("areas_to_improve")
    private List<String> areasToImprove;

    @SerializedName("evaluator_version")
    private String evaluatorVersion;

    @Nullable
    public Double getScore() {
        return score;
    }

    @Nullable
    public Double getConfidence() {
        return confidence;
    }

    @Nullable
    public String getStatus() {
        return status;
    }

    @Nullable
    public String getEvidenceSummary() {
        return evidenceSummary;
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

    @Nullable
    public String getEvaluatorVersion() {
        return evaluatorVersion;
    }
}
