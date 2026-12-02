package com.talha.speakwiseai.util;

import androidx.annotation.Nullable;

import com.talha.speakwiseai.data.model.LearningTier;

import java.util.regex.Pattern;

/**
 * Pure Java validation utilities for authentication and user profile forms.
 */
public final class ValidationUtils {

    public static final int MIN_PASSWORD_LENGTH = 6;
    public static final int MIN_NAME_LENGTH = 2;
    public static final int MAX_NAME_LENGTH = 80;
    public static final int MAX_GOAL_LENGTH = 200;

    private static final Pattern EMAIL_PATTERN = Pattern.compile(
            "^[A-Za-z0-9+_.-]+@[A-Za-z0-9.-]+\\.[A-Za-z]{2,}$"
    );

    private ValidationUtils() {
        // Utility class
    }

    public static boolean isValidEmail(@Nullable String email) {
        if (email == null) {
            return false;
        }
        String trimmed = email.trim();
        return !trimmed.isEmpty() && EMAIL_PATTERN.matcher(trimmed).matches();
    }

    @Nullable
    public static String validateDisplayName(@Nullable String displayName) {
        if (displayName == null || displayName.trim().isEmpty()) {
            return "Please enter your full name.";
        }
        int length = displayName.trim().length();
        if (length < MIN_NAME_LENGTH) {
            return "Name must be at least " + MIN_NAME_LENGTH + " characters.";
        }
        if (length > MAX_NAME_LENGTH) {
            return "Name must be " + MAX_NAME_LENGTH + " characters or fewer.";
        }
        return null;
    }

    @Nullable
    public static String validateEmail(@Nullable String email) {
        if (email == null || email.trim().isEmpty()) {
            return "Please enter your email address.";
        }
        if (!isValidEmail(email)) {
            return "Please enter a valid email address.";
        }
        return null;
    }

    @Nullable
    public static String validatePassword(@Nullable String password) {
        if (password == null || password.isEmpty()) {
            return "Please enter your password.";
        }
        if (password.length() < MIN_PASSWORD_LENGTH) {
            return "Password must be at least " + MIN_PASSWORD_LENGTH + " characters.";
        }
        return null;
    }

    @Nullable
    public static String validateLogin(@Nullable String email, @Nullable String password) {
        String emailError = validateEmail(email);
        if (emailError != null) {
            return emailError;
        }
        return validatePassword(password);
    }

    @Nullable
    public static String validateRegistration(
            @Nullable String displayName,
            @Nullable String email,
            @Nullable String password,
            @Nullable String confirmPassword
    ) {
        String nameError = validateDisplayName(displayName);
        if (nameError != null) {
            return nameError;
        }
        String emailError = validateEmail(email);
        if (emailError != null) {
            return emailError;
        }
        String passwordError = validatePassword(password);
        if (passwordError != null) {
            return passwordError;
        }
        if (confirmPassword == null || !password.equals(confirmPassword)) {
            return "Passwords do not match.";
        }
        return null;
    }

    @Nullable
    public static String validateProfileInput(
            @Nullable String displayName,
            @Nullable String speakingGoal,
            @Nullable LearningTier selectedTier
    ) {
        String nameError = validateDisplayName(displayName);
        if (nameError != null) {
            return nameError;
        }
        if (speakingGoal != null && speakingGoal.trim().length() > MAX_GOAL_LENGTH) {
            return "Speaking goal must be " + MAX_GOAL_LENGTH + " characters or fewer.";
        }
        if (selectedTier == null) {
            return "Please select your SpeakWise Learning Tier.";
        }
        return null;
    }
}
