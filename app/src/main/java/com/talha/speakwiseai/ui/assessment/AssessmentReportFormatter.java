package com.talha.speakwiseai.ui.assessment;

import androidx.annotation.NonNull;
import androidx.annotation.Nullable;

import com.talha.speakwiseai.data.model.ConversationSession;
import com.talha.speakwiseai.data.remote.api.dto.DimensionResultDto;

import java.util.List;
import java.util.Locale;

/**
 * Pure-Java presentation and navigation-guard helpers for {@link AssessmentReportActivity}.
 * Never converts null or unavailable dimension scores into zero and never fabricates bullets.
 */
public final class AssessmentReportFormatter {

    public static final String STATUS_SCORED = "SCORED";
    public static final String STATUS_LOW_CONFIDENCE = "LOW_CONFIDENCE";
    public static final String STATUS_UNAVAILABLE = "UNAVAILABLE";

    private AssessmentReportFormatter() {
        // Utility class
    }

    /**
     * Assessment entry is permitted ONLY for completed sessions with a non-empty session ID.
     */
    public static boolean canLaunchAssessment(@Nullable ConversationSession session) {
        if (session == null || session.isActive()) {
            return false;
        }
        String sid = session.getSessionId();
        return sid != null && !sid.trim().isEmpty();
    }

    @NonNull
    public static String formatProgressStage(@Nullable String stage) {
        if (stage == null) {
            return "Preparing assessment";
        }
        switch (stage.trim().toUpperCase(Locale.US)) {
            case "QUEUED":
                return "Queued for assessment";
            case "LOADING_SESSION":
                return "Loading conversation turns";
            case "EVALUATING":
                return "Evaluating fluency, grammar, pronunciation, vocabulary, and coherence";
            case "AGGREGATING":
                return "Finalizing assessment report";
            case "DONE":
                return "Assessment complete";
            case "FAILED":
                return "Assessment failed";
            default:
                return "Preparing assessment";
        }
    }

    @NonNull
    public static String normalizeDimensionStatus(@Nullable DimensionResultDto dim) {
        if (dim == null || dim.getStatus() == null) {
            return STATUS_UNAVAILABLE;
        }
        String upper = dim.getStatus().trim().toUpperCase(Locale.US);
        if (STATUS_SCORED.equals(upper) && dim.getScore() != null) {
            return STATUS_SCORED;
        }
        if (STATUS_LOW_CONFIDENCE.equals(upper) && dim.getScore() != null) {
            return STATUS_LOW_CONFIDENCE;
        }
        return STATUS_UNAVAILABLE;
    }

    @NonNull
    public static String formatDimensionStatusLabel(@Nullable DimensionResultDto dim) {
        String status = normalizeDimensionStatus(dim);
        if (STATUS_SCORED.equals(status)) {
            return "Scored";
        }
        if (STATUS_LOW_CONFIDENCE.equals(status)) {
            return "Low Confidence";
        }
        return "Unavailable";
    }

    /**
     * Formats numeric score only when present and dimension is not UNAVAILABLE.
     * Never formats a null score as 0 or 0.0.
     */
    @NonNull
    public static String formatDimensionScore(@Nullable DimensionResultDto dim) {
        String status = normalizeDimensionStatus(dim);
        if (STATUS_UNAVAILABLE.equals(status) || dim == null || dim.getScore() == null) {
            return "Unavailable";
        }
        return String.format(Locale.US, "%.1f / 100", dim.getScore());
    }

    /**
     * Formats confidence indicator when available; returns null for unavailable dimensions
     * or missing confidence so the UI hides the confidence line cleanly.
     */
    @Nullable
    public static String formatConfidenceLabel(@Nullable DimensionResultDto dim) {
        String status = normalizeDimensionStatus(dim);
        if (STATUS_UNAVAILABLE.equals(status) || dim == null || dim.getConfidence() == null) {
            return null;
        }
        double conf = dim.getConfidence();
        int pct = (int) Math.round(Math.max(0.0, Math.min(1.0, conf)) * 100.0);
        if (conf >= 0.80) {
            return String.format(Locale.US, "High confidence (%d%%)", pct);
        }
        if (conf >= 0.55) {
            return String.format(Locale.US, "Moderate confidence (%d%%)", pct);
        }
        return String.format(Locale.US, "Low confidence (%d%%)", pct);
    }

    /**
     * Formats non-empty strengths/improvements into bullet lines; returns null when empty
     * so empty sections are hidden rather than displaying placeholder text.
     */
    @Nullable
    public static String formatBulletList(@Nullable List<String> items) {
        if (items == null || items.isEmpty()) {
            return null;
        }
        StringBuilder sb = new StringBuilder();
        for (String item : items) {
            if (item == null) {
                continue;
            }
            String trimmed = item.trim();
            if (trimmed.isEmpty()) {
                continue;
            }
            if (sb.length() > 0) {
                sb.append('\n');
            }
            sb.append("• ").append(trimmed);
        }
        return sb.length() > 0 ? sb.toString() : null;
    }

    @NonNull
    public static String formatOverallScore(@Nullable Double overallScore) {
        if (overallScore == null || !Double.isFinite(overallScore)) {
            return "Not available";
        }
        return String.format(Locale.US, "%.1f / 100", overallScore);
    }

    @Nullable
    public static String formatLearningTier(@Nullable String tier) {
        if (tier == null) {
            return null;
        }
        switch (tier.trim().toUpperCase(Locale.US)) {
            case "FOUNDATION":
                return "Foundation";
            case "DEVELOPING":
                return "Developing";
            case "COMPETENT":
                return "Competent";
            case "ADVANCED":
                return "Advanced";
            default:
                return null;
        }
    }

    @Nullable
    public static String formatOverallConfidence(@Nullable Double confidence) {
        if (confidence == null || !Double.isFinite(confidence)) {
            return null;
        }
        int pct = (int) Math.round(Math.max(0.0, Math.min(1.0, confidence)) * 100.0);
        return String.format(Locale.US, "Confidence: %d%%", pct);
    }
}
