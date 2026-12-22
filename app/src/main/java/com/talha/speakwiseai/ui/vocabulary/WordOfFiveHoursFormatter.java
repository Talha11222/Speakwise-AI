package com.talha.speakwiseai.ui.vocabulary;

import androidx.annotation.NonNull;
import androidx.annotation.Nullable;

import java.util.Locale;

/**
 * Pure-Java presentation helpers for the "Word of 5 Hours" card and Learnt Words sheet.
 */
public final class WordOfFiveHoursFormatter {

    private WordOfFiveHoursFormatter() {
        // Utility class
    }

    @NonNull
    public static String formatCountdown(int secondsUntilNext) {
        if (secondsUntilNext <= 0) {
            return "New word ready";
        }
        int totalMinutes = Math.max(1, (secondsUntilNext + 59) / 60);
        int hours = totalMinutes / 60;
        int minutes = totalMinutes % 60;
        if (hours > 0) {
            return String.format(Locale.US, "Next in %dh %dm", hours, minutes);
        }
        return String.format(Locale.US, "Next in %dm", minutes);
    }

    @NonNull
    public static String formatMeta(
            @Nullable String phonetic,
            @Nullable String partOfSpeech
    ) {
        String cleanPhonetic = phonetic != null ? phonetic.trim() : "";
        String cleanPos = partOfSpeech != null ? partOfSpeech.trim() : "";
        if (!cleanPhonetic.isEmpty() && !cleanPos.isEmpty()) {
            return cleanPhonetic + " • " + cleanPos;
        }
        if (!cleanPhonetic.isEmpty()) {
            return cleanPhonetic;
        }
        return cleanPos;
    }

    @NonNull
    public static String formatLearntButtonLabel(int count) {
        int safeCount = Math.max(0, count);
        return String.format(Locale.US, "Learnt Words (%d)", safeCount);
    }
}
