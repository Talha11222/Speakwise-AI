package com.talha.speakwiseai;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertTrue;

import com.talha.speakwiseai.data.model.LearningTier;
import com.talha.speakwiseai.data.model.UserProfile;
import com.talha.speakwiseai.util.Resource;
import com.talha.speakwiseai.util.ValidationUtils;

import org.junit.Test;

/**
 * Unit tests for Milestone 1 input validation, SpeakWise Learning Tier mapping,
 * UserProfile serialization invariants, and Resource state wrappers.
 */
public class ValidationAndTierTest {

    @Test
    public void emailValidation_acceptsValidAndRejectsInvalidEmails() {
        assertTrue(ValidationUtils.isValidEmail("student@university.edu"));
        assertTrue(ValidationUtils.isValidEmail("  talha.khan+test@gmail.com  "));

        assertFalse(ValidationUtils.isValidEmail(null));
        assertFalse(ValidationUtils.isValidEmail(""));
        assertFalse(ValidationUtils.isValidEmail("   "));
        assertFalse(ValidationUtils.isValidEmail("missing-at-symbol.com"));
        assertFalse(ValidationUtils.isValidEmail("user@domain"));
    }

    @Test
    public void loginValidation_checksEmailAndMinimumPasswordLength() {
        assertNull(ValidationUtils.validateLogin("user@example.com", "secret123"));
        assertNotNull(ValidationUtils.validateLogin("", "secret123"));
        assertNotNull(ValidationUtils.validateLogin("bad-email", "secret123"));
        assertNotNull(ValidationUtils.validateLogin("user@example.com", "12345"));
    }

    @Test
    public void registrationValidation_enforcesNamePasswordAndConfirmationMatch() {
        assertNull(ValidationUtils.validateRegistration(
                "Talha",
                "talha@example.com",
                "password123",
                "password123"
        ));

        assertEquals(
                "Please enter your full name.",
                ValidationUtils.validateRegistration("", "talha@example.com", "password123", "password123")
        );
        assertEquals(
                "Name must be at least 2 characters.",
                ValidationUtils.validateRegistration("T", "talha@example.com", "password123", "password123")
        );
        assertEquals(
                "Passwords do not match.",
                ValidationUtils.validateRegistration("Talha", "talha@example.com", "password123", "different123")
        );
    }

    @Test
    public void profileValidation_enforcesTierAndGoalLengthBounds() {
        assertNull(ValidationUtils.validateProfileInput(
                "Talha",
                "Speak clearly during my final year project viva",
                LearningTier.COMPETENT
        ));

        assertNotNull(ValidationUtils.validateProfileInput("Talha", "Goal", null));

        StringBuilder tooLongGoal = new StringBuilder();
        for (int i = 0; i < ValidationUtils.MAX_GOAL_LENGTH + 5; i++) {
            tooLongGoal.append('a');
        }
        assertNotNull(ValidationUtils.validateProfileInput(
                "Talha",
                tooLongGoal.toString(),
                LearningTier.DEVELOPING
        ));
    }

    @Test
    public void learningTier_mapsScoresAndStringsAccurately() {
        assertEquals(LearningTier.FOUNDATION, LearningTier.fromScore(-5.0));
        assertEquals(LearningTier.FOUNDATION, LearningTier.fromScore(0.0));
        assertEquals(LearningTier.FOUNDATION, LearningTier.fromScore(39.9));
        assertEquals(LearningTier.DEVELOPING, LearningTier.fromScore(40.0));
        assertEquals(LearningTier.DEVELOPING, LearningTier.fromScore(59.9));
        assertEquals(LearningTier.COMPETENT, LearningTier.fromScore(60.0));
        assertEquals(LearningTier.COMPETENT, LearningTier.fromScore(79.9));
        assertEquals(LearningTier.ADVANCED, LearningTier.fromScore(80.0));
        assertEquals(LearningTier.ADVANCED, LearningTier.fromScore(115.0));

        assertEquals(LearningTier.COMPETENT, LearningTier.fromString("competent"));
        assertEquals(LearningTier.ADVANCED, LearningTier.fromString("ADVANCED"));
        assertEquals(LearningTier.FOUNDATION, LearningTier.fromString(null));
        assertEquals(LearningTier.FOUNDATION, LearningTier.fromString("unknown_tier"));
    }

    @Test
    public void userProfile_preservesFirestoreFieldsAndTierEnumConversion() {
        UserProfile emptyProfile = new UserProfile();
        assertEquals(LearningTier.FOUNDATION, emptyProfile.getLearningTierEnum());

        UserProfile profile = new UserProfile(
                "uid-123",
                "talha@example.com",
                "Talha",
                LearningTier.DEVELOPING,
                "Daily speaking fluency",
                true,
                1000L,
                2000L
        );

        assertEquals("uid-123", profile.getUid());
        assertEquals("DEVELOPING", profile.getLearningTier());
        assertEquals(LearningTier.DEVELOPING, profile.getLearningTierEnum());
        assertTrue(profile.isProfileCompleted());

        profile.setLearningTierEnum(LearningTier.ADVANCED);
        assertEquals("ADVANCED", profile.getLearningTier());
    }

    @Test
    public void resourceWrapper_exposesExpectedStatusDataAndError() {
        Resource<String> loading = Resource.loading("cached");
        assertEquals(Resource.Status.LOADING, loading.getStatus());
        assertEquals("cached", loading.getData());

        Resource<String> success = Resource.success("done");
        assertEquals(Resource.Status.SUCCESS, success.getStatus());
        assertEquals("done", success.getData());
        assertNull(success.getMessage());

        Resource<String> error = Resource.error("Network failure", null);
        assertEquals(Resource.Status.ERROR, error.getStatus());
        assertEquals("Network failure", error.getMessage());
    }
}
