package com.talha.speakwiseai.data.model;

import java.util.Locale;

/**
 * Project-defined internal speaking proficiency tiers for SpeakWise AI.
 * These tiers are educational indicators on a 0-100 internal scale and do NOT
 * represent certified CEFR, IELTS, or TOEFL proficiency levels.
 */
public enum LearningTier {
    FOUNDATION(
            "Foundation",
            0,
            39,
            "Building basic intelligible phrases and everyday vocabulary."
    ),
    DEVELOPING(
            "Developing",
            40,
            59,
            "Communicating routine ideas with occasional hesitations or grammar slips."
    ),
    COMPETENT(
            "Competent",
            60,
            79,
            "Sustained, clear speaking with generally accurate grammar and vocabulary."
    ),
    ADVANCED(
            "Advanced",
            80,
            100,
            "Well-organized, fluent, and lexically varied spoken English."
    );

    private final String displayName;
    private final int minScore;
    private final int maxScore;
    private final String description;

    LearningTier(String displayName, int minScore, int maxScore, String description) {
        this.displayName = displayName;
        this.minScore = minScore;
        this.maxScore = maxScore;
        this.description = description;
    }

    public String getDisplayName() {
        return displayName;
    }

    public int getMinScore() {
        return minScore;
    }

    public int getMaxScore() {
        return maxScore;
    }

    public String getScoreBandText() {
        return String.format(Locale.US, "%d - %d", minScore, maxScore);
    }

    public String getTitleWithScoreBand() {
        return String.format(Locale.US, "%s (%s)", displayName, getScoreBandText());
    }

    public String getDescription() {
        return description;
    }

    /**
     * Parses a persisted tier key safely, defaulting to FOUNDATION if null or unrecognized.
     */
    public static LearningTier fromString(String rawTier) {
        if (rawTier == null || rawTier.trim().isEmpty()) {
            return FOUNDATION;
        }
        String normalized = rawTier.trim().toUpperCase(Locale.US);
        for (LearningTier tier : values()) {
            if (tier.name().equals(normalized)
                    || tier.displayName.toUpperCase(Locale.US).equals(normalized)) {
                return tier;
            }
        }
        return FOUNDATION;
    }

    /**
     * Maps an internal 0-100 composite score to the corresponding SpeakWise Learning Tier.
     */
    public static LearningTier fromScore(double score) {
        double clamped = Math.max(0.0, Math.min(100.0, score));
        if (clamped < 40.0) {
            return FOUNDATION;
        } else if (clamped < 60.0) {
            return DEVELOPING;
        } else if (clamped < 80.0) {
            return COMPETENT;
        } else {
            return ADVANCED;
        }
    }
}
