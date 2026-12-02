package com.talha.speakwiseai.data.repository;

import androidx.annotation.NonNull;
import androidx.annotation.Nullable;

import com.google.firebase.FirebaseNetworkException;
import com.google.firebase.auth.FirebaseAuth;
import com.google.firebase.auth.FirebaseAuthInvalidCredentialsException;
import com.google.firebase.auth.FirebaseAuthInvalidUserException;
import com.google.firebase.auth.FirebaseAuthUserCollisionException;
import com.google.firebase.auth.FirebaseAuthWeakPasswordException;
import com.google.firebase.auth.FirebaseUser;
import com.google.firebase.auth.UserProfileChangeRequest;

/**
 * Repository handling Firebase Authentication operations (login, registration, session, logout).
 */
public class AuthRepository {

    public interface AuthCallback {
        void onSuccess(@NonNull FirebaseUser user);
        void onError(@NonNull String errorMessage);
    }

    private final FirebaseAuth firebaseAuth;

    public AuthRepository() {
        this(FirebaseAuth.getInstance());
    }

    public AuthRepository(@NonNull FirebaseAuth firebaseAuth) {
        this.firebaseAuth = firebaseAuth;
    }

    @Nullable
    public FirebaseUser getCurrentUser() {
        return firebaseAuth.getCurrentUser();
    }

    @Nullable
    public String getCurrentUid() {
        FirebaseUser user = firebaseAuth.getCurrentUser();
        return user != null ? user.getUid() : null;
    }

    public boolean isUserSignedIn() {
        return firebaseAuth.getCurrentUser() != null;
    }

    public void login(
            @NonNull String email,
            @NonNull String password,
            @NonNull AuthCallback callback
    ) {
        firebaseAuth.signInWithEmailAndPassword(email.trim(), password)
                .addOnCompleteListener(task -> {
                    if (task.isSuccessful() && firebaseAuth.getCurrentUser() != null) {
                        callback.onSuccess(firebaseAuth.getCurrentUser());
                    } else {
                        callback.onError(mapAuthException(task.getException()));
                    }
                });
    }

    public void register(
            @NonNull String displayName,
            @NonNull String email,
            @NonNull String password,
            @NonNull AuthCallback callback
    ) {
        String trimmedName = displayName.trim();
        String trimmedEmail = email.trim();

        firebaseAuth.createUserWithEmailAndPassword(trimmedEmail, password)
                .addOnCompleteListener(task -> {
                    FirebaseUser user = firebaseAuth.getCurrentUser();
                    if (!task.isSuccessful() || user == null) {
                        callback.onError(mapAuthException(task.getException()));
                        return;
                    }

                    UserProfileChangeRequest profileUpdates = new UserProfileChangeRequest.Builder()
                            .setDisplayName(trimmedName)
                            .build();

                    user.updateProfile(profileUpdates)
                            .addOnCompleteListener(updateTask -> callback.onSuccess(user));
                });
    }

    public void logout() {
        firebaseAuth.signOut();
    }

    @NonNull
    private String mapAuthException(@Nullable Exception exception) {
        if (exception == null) {
            return "Authentication failed. Please try again.";
        }
        if (exception instanceof FirebaseAuthWeakPasswordException) {
            return "Password is too weak. Please use at least 6 characters.";
        }
        if (exception instanceof FirebaseAuthUserCollisionException) {
            return "An account with this email address already exists.";
        }
        if (exception instanceof FirebaseAuthInvalidUserException) {
            return "No account found with this email address.";
        }
        if (exception instanceof FirebaseAuthInvalidCredentialsException) {
            return "Invalid email or password. Please check your credentials.";
        }
        if (exception instanceof FirebaseNetworkException) {
            return "Network error. Please check your internet connection and try again.";
        }
        String message = exception.getLocalizedMessage();
        return (message != null && !message.trim().isEmpty())
                ? message
                : "Authentication failed. Please try again.";
    }
}
