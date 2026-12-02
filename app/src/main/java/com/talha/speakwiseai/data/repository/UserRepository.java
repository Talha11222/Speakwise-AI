package com.talha.speakwiseai.data.repository;

import androidx.annotation.NonNull;
import androidx.annotation.Nullable;

import com.google.firebase.auth.FirebaseAuth;
import com.google.firebase.auth.FirebaseUser;
import com.google.firebase.firestore.DocumentReference;
import com.google.firebase.firestore.FirebaseFirestore;
import com.google.firebase.firestore.FirebaseFirestoreException;
import com.talha.speakwiseai.data.model.LearningTier;
import com.talha.speakwiseai.data.model.UserProfile;

/**
 * Repository managing user profile persistence in Cloud Firestore under {@code users/{uid}}.
 * Every operation is strictly scoped to the currently authenticated Firebase user's UID.
 */
public class UserRepository {

    public static final String COLLECTION_USERS = "users";

    public interface ProfileCallback {
        void onSuccess(@Nullable UserProfile profile);
        void onError(@NonNull String errorMessage);
    }

    private final FirebaseFirestore firestore;
    private final FirebaseAuth firebaseAuth;

    public UserRepository() {
        this(FirebaseFirestore.getInstance(), FirebaseAuth.getInstance());
    }

    public UserRepository(
            @NonNull FirebaseFirestore firestore,
            @NonNull FirebaseAuth firebaseAuth
    ) {
        this.firestore = firestore;
        this.firebaseAuth = firebaseAuth;
    }

    /**
     * Retrieves the signed-in user's profile from {@code users/{uid}}.
     * Passes {@code null} to {@link ProfileCallback#onSuccess(UserProfile)} if the document does not exist yet.
     */
    public void getCurrentUserProfile(@NonNull ProfileCallback callback) {
        FirebaseUser currentUser = firebaseAuth.getCurrentUser();
        if (currentUser == null) {
            callback.onError("User session expired. Please log in again.");
            return;
        }

        String uid = currentUser.getUid();
        firestore.collection(COLLECTION_USERS)
                .document(uid)
                .get()
                .addOnSuccessListener(snapshot -> {
                    if (snapshot == null || !snapshot.exists()) {
                        callback.onSuccess(null);
                        return;
                    }
                    UserProfile profile = snapshot.toObject(UserProfile.class);
                    if (profile != null && (profile.getUid() == null || profile.getUid().isEmpty())) {
                        profile.setUid(uid);
                    }
                    callback.onSuccess(profile);
                })
                .addOnFailureListener(e -> callback.onError(mapFirestoreException(e)));
    }

    /**
     * Creates or updates the authenticated user's profile at {@code users/{uid}},
     * preserving {@code createdAt} if the profile already exists.
     */
    public void saveCurrentUserProfile(
            @NonNull String displayName,
            @NonNull LearningTier learningTier,
            @Nullable String speakingGoal,
            @NonNull ProfileCallback callback
    ) {
        FirebaseUser currentUser = firebaseAuth.getCurrentUser();
        if (currentUser == null) {
            callback.onError("User session expired. Please log in again.");
            return;
        }

        String uid = currentUser.getUid();
        String email = currentUser.getEmail() != null ? currentUser.getEmail() : "";
        String cleanName = displayName.trim();
        String cleanGoal = speakingGoal != null ? speakingGoal.trim() : "";
        long now = System.currentTimeMillis();

        DocumentReference userDocRef = firestore.collection(COLLECTION_USERS).document(uid);

        userDocRef.get()
                .addOnSuccessListener(existingSnapshot -> {
                    long createdAt = now;
                    if (existingSnapshot != null && existingSnapshot.exists()) {
                        Long existingCreatedAt = existingSnapshot.getLong("createdAt");
                        if (existingCreatedAt != null && existingCreatedAt > 0L) {
                            createdAt = existingCreatedAt;
                        }
                    }

                    UserProfile updatedProfile = new UserProfile(
                            uid,
                            email,
                            cleanName,
                            learningTier,
                            cleanGoal,
                            true,
                            createdAt,
                            now
                    );

                    userDocRef.set(updatedProfile)
                            .addOnSuccessListener(unused -> callback.onSuccess(updatedProfile))
                            .addOnFailureListener(e -> callback.onError(mapFirestoreException(e)));
                })
                .addOnFailureListener(e -> callback.onError(mapFirestoreException(e)));
    }

    @NonNull
    private String mapFirestoreException(@Nullable Exception exception) {
        if (exception instanceof FirebaseFirestoreException) {
            FirebaseFirestoreException firestoreException = (FirebaseFirestoreException) exception;
            if (firestoreException.getCode() == FirebaseFirestoreException.Code.PERMISSION_DENIED) {
                return "Permission denied accessing profile. Check Firestore Security Rules in Firebase Console.";
            }
            if (firestoreException.getCode() == FirebaseFirestoreException.Code.UNAVAILABLE) {
                return "Unable to reach Cloud Firestore. Please check your internet connection.";
            }
        }
        String message = exception != null ? exception.getLocalizedMessage() : null;
        return (message != null && !message.trim().isEmpty())
                ? message
                : "Failed to access user profile.";
    }
}
