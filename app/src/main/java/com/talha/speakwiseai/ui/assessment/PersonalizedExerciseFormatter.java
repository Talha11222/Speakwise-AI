package com.talha.speakwiseai.ui.assessment;

import androidx.annotation.NonNull;
import androidx.annotation.Nullable;

import java.util.List;
import java.util.Locale;

/**
 * Pure-Java formatting helpers for {@link PersonalizedExercisesActivity}.
 */
public final class PersonalizedExerciseFormatter {

    public static final String TYPE_MULTIPLE_CHOICE = "MULTIPLE_CHOICE";
    public static final String TYPE_SPEAKING_DRILL = "SPEAKING_DRILL";

    private PersonalizedExerciseFormatter() {
        // Utility class
    }

    @NonNull
    public static String formatDimensionLabel(@Nullable String dimension) {
        if (dimension == null || dimension.trim().isEmpty()) {
            return "Practice";
        }
        switch (dimension.trim().toLowerCase(Locale.US)) {
            case "grammar":
                return "Grammar";
            case "vocabulary":
                return "Vocabulary";
            case "coherence":
                return "Coherence";
            case "pronunciation":
                return "Pronunciation";
            case "fluency":
                return "Fluency";
            default:
                String clean = dimension.trim();
                return clean.substring(0, 1).toUpperCase(Locale.US)
                        + clean.substring(1).toLowerCase(Locale.US);
        }
    }

    @NonNull
    public static String formatExerciseTypeLabel(@Nullable String exerciseType) {
        if (TYPE_MULTIPLE_CHOICE.equalsIgnoreCase(exerciseType != null ? exerciseType.trim() : "")) {
            return "Quick Check";
        }
        return "Speaking Drill";
    }

    @NonNull
    public static String formatProgressLabel(int currentIndex, int totalCount) {
        if (totalCount <= 0) {
            return "Exercise 0 of 0";
        }
        int safeCurrent = Math.max(1, Math.min(currentIndex + 1, totalCount));
        return String.format(Locale.US, "Exercise %d of %d", safeCurrent, totalCount);
    }

    @NonNull
    public static String formatFocusHeader(
            @Nullable String primaryDimension,
            @Nullable String secondaryDimension
    ) {
        String primary = formatDimensionLabel(primaryDimension);
        if (secondaryDimension != null && !secondaryDimension.trim().isEmpty()) {
            return String.format(
                    Locale.US,
                    "Focus: %s & %s",
                    primary,
                    formatDimensionLabel(secondaryDimension)
            );
        }
        return String.format(Locale.US, "Focus: %s", primary);
    }

    @Nullable
    public static String formatTargetsLine(@Nullable List<String> targets) {
        if (targets == null || targets.isEmpty()) {
            return null;
        }
        StringBuilder sb = new StringBuilder();
        for (String item : targets) {
            if (item == null) {
                continue;
            }
            String trimmed = item.trim();
            if (trimmed.isEmpty()) {
                continue;
            }
            if (sb.length() > 0) {
                sb.append("  •  ");
            }
            sb.append(trimmed);
        }
        return sb.length() > 0 ? sb.toString() : null;
    }

    @NonNull
    public static String formatCompletionSummary(
            int totalCompleted,
            int mcqTotal,
            int mcqCorrect
    ) {
        return formatCompletionSummaryWithSpeaking(totalCompleted, mcqTotal, mcqCorrect, 0, 0);
    }

    @NonNull
    public static String formatCompletionSummaryWithSpeaking(
            int totalCompleted,
            int mcqTotal,
            int mcqCorrect,
            int speakingTotal,
            int speakingPassed
    ) {
        StringBuilder sb = new StringBuilder();
        sb.append(String.format(Locale.US, "You completed %d personalized drills", totalCompleted));
        if (mcqTotal > 0 && speakingTotal > 0) {
            sb.append(String.format(
                    Locale.US,
                    " (%d/%d quick checks correct, %d/%d speaking drills passed).",
                    mcqCorrect,
                    mcqTotal,
                    speakingPassed,
                    speakingTotal
            ));
        } else if (mcqTotal > 0) {
            sb.append(String.format(
                    Locale.US,
                    " and answered %d of %d quick checks correctly.",
                    mcqCorrect,
                    mcqTotal
            ));
        } else if (speakingTotal > 0) {
            sb.append(String.format(
                    Locale.US,
                    " (%d/%d speaking drills passed).",
                    speakingPassed,
                    speakingTotal
            ));
        } else {
            sb.append('.');
        }
        return sb.toString();
    }

    @NonNull
    public static String formatSpeakingResultHeader(boolean passed, double score) {
        String label = passed ? "Passed" : "Try Again";
        return String.format(Locale.US, "%s • %.1f / 100", label, score);
    }

    @Nullable
    public static String formatTargetsSummary(
            @Nullable List<String> hits,
            @Nullable List<String> missed
    ) {
        StringBuilder sb = new StringBuilder();
        if (hits != null && !hits.isEmpty()) {
            sb.append("Hit: ").append(String.join(", ", hits));
        }
        if (missed != null && !missed.isEmpty()) {
            if (sb.length() > 0) {
                sb.append("  |  ");
            }
            sb.append("Missed: ").append(String.join(", ", missed));
        }
        return sb.length() > 0 ? sb.toString() : null;
    }

    @NonNull
    public static String formatRecordingTimer(long elapsedMs) {
        long totalSeconds = Math.max(0L, elapsedMs / 1000L);
        long minutes = totalSeconds / 60L;
        long seconds = totalSeconds % 60L;
        return String.format(Locale.US, "Recording... %d:%02d", minutes, seconds);
    }
}
