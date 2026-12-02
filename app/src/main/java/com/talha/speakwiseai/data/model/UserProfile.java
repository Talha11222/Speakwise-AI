package com.talha.speakwiseai.data.model;

import com.google.firebase.firestore.Exclude;

/**
 * Firestore document model stored at {@code users/{uid}}.
 * Requires a public no-argument constructor and standard getters/setters for Firestore serialization.
 */
public class UserProfile {

    private String uid;
    private String email;
    private String displayName;
    private String learningTier;
    private String speakingGoal;
    private boolean profileCompleted;
    private long createdAt;
    private long updatedAt;

    public UserProfile() {
        // Required empty constructor for Cloud Firestore deserialization
    }

    public UserProfile(
            String uid,
            String email,
            String displayName,
            LearningTier tier,
            String speakingGoal,
            boolean profileCompleted,
            long createdAt,
            long updatedAt
    ) {
        this.uid = uid;
        this.email = email;
        this.displayName = displayName;
        this.learningTier = (tier != null ? tier : LearningTier.FOUNDATION).name();
        this.speakingGoal = speakingGoal != null ? speakingGoal : "";
        this.profileCompleted = profileCompleted;
        this.createdAt = createdAt;
        this.updatedAt = updatedAt;
    }

    public String getUid() {
        return uid;
    }

    public void setUid(String uid) {
        this.uid = uid;
    }

    public String getEmail() {
        return email;
    }

    public void setEmail(String email) {
        this.email = email;
    }

    public String getDisplayName() {
        return displayName;
    }

    public void setDisplayName(String displayName) {
        this.displayName = displayName;
    }

    public String getLearningTier() {
        return learningTier;
    }

    public void setLearningTier(String learningTier) {
        this.learningTier = learningTier;
    }

    public String getSpeakingGoal() {
        return speakingGoal;
    }

    public void setSpeakingGoal(String speakingGoal) {
        this.speakingGoal = speakingGoal;
    }

    public boolean isProfileCompleted() {
        return profileCompleted;
    }

    public void setProfileCompleted(boolean profileCompleted) {
        this.profileCompleted = profileCompleted;
    }

    public long getCreatedAt() {
        return createdAt;
    }

    public void setCreatedAt(long createdAt) {
        this.createdAt = createdAt;
    }

    public long getUpdatedAt() {
        return updatedAt;
    }

    public void setUpdatedAt(long updatedAt) {
        this.updatedAt = updatedAt;
    }

    @Exclude
    public LearningTier getLearningTierEnum() {
        return LearningTier.fromString(learningTier);
    }

    @Exclude
    public void setLearningTierEnum(LearningTier tier) {
        this.learningTier = (tier != null ? tier : LearningTier.FOUNDATION).name();
    }
}
