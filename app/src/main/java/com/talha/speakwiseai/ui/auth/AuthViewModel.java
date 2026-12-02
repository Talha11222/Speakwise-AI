package com.talha.speakwiseai.ui.auth;

import androidx.annotation.NonNull;
import androidx.annotation.Nullable;
import androidx.lifecycle.LiveData;
import androidx.lifecycle.MutableLiveData;
import androidx.lifecycle.ViewModel;

import com.google.firebase.auth.FirebaseUser;
import com.talha.speakwiseai.data.model.UserProfile;
import com.talha.speakwiseai.data.repository.AuthRepository;
import com.talha.speakwiseai.data.repository.UserRepository;
import com.talha.speakwiseai.util.Resource;
import com.talha.speakwiseai.util.ValidationUtils;

/**
 * ViewModel handling authentication actions and post-authentication routing decisions.
 */
public class AuthViewModel extends ViewModel {

    public enum Destination {
        DASHBOARD,
        PROFILE_SETUP
    }

    public static final class AuthNavigationResult {
        @NonNull
        private final Destination destination;
        @Nullable
        private final String prefillDisplayName;

        public AuthNavigationResult(
                @NonNull Destination destination,
                @Nullable String prefillDisplayName
        ) {
            this.destination = destination;
            this.prefillDisplayName = prefillDisplayName;
        }

        @NonNull
        public Destination getDestination() {
            return destination;
        }

        @Nullable
        public String getPrefillDisplayName() {
            return prefillDisplayName;
        }
    }

    private final AuthRepository authRepository;
    private final UserRepository userRepository;

    private final MutableLiveData<Resource<AuthNavigationResult>> sessionRouteState =
            new MutableLiveData<>();
    private final MutableLiveData<Resource<AuthNavigationResult>> loginState =
            new MutableLiveData<>();
    private final MutableLiveData<Resource<AuthNavigationResult>> registerState =
            new MutableLiveData<>();

    public AuthViewModel() {
        this(new AuthRepository(), new UserRepository());
    }

    public AuthViewModel(
            @NonNull AuthRepository authRepository,
            @NonNull UserRepository userRepository
    ) {
        this.authRepository = authRepository;
        this.userRepository = userRepository;
    }

    public boolean isUserSignedIn() {
        return authRepository.isUserSignedIn();
    }

    public LiveData<Resource<AuthNavigationResult>> getSessionRouteState() {
        return sessionRouteState;
    }

    public LiveData<Resource<AuthNavigationResult>> getLoginState() {
        return loginState;
    }

    public LiveData<Resource<AuthNavigationResult>> getRegisterState() {
        return registerState;
    }

    /**
     * Checks an existing signed-in Firebase session and determines whether the user
     * has completed their Firestore profile setup.
     */
    public void verifyExistingSession() {
        FirebaseUser currentUser = authRepository.getCurrentUser();
        if (currentUser == null) {
            return;
        }
        sessionRouteState.setValue(Resource.loading());
        resolveDestinationForUser(currentUser, sessionRouteState);
    }

    public void login(@Nullable String email, @Nullable String password) {
        String validationError = ValidationUtils.validateLogin(email, password);
        if (validationError != null) {
            loginState.setValue(Resource.error(validationError, null));
            return;
        }

        loginState.setValue(Resource.loading());
        authRepository.login(email.trim(), password, new AuthRepository.AuthCallback() {
            @Override
            public void onSuccess(@NonNull FirebaseUser user) {
                resolveDestinationForUser(user, loginState);
            }

            @Override
            public void onError(@NonNull String errorMessage) {
                loginState.setValue(Resource.error(errorMessage, null));
            }
        });
    }

    public void register(
            @Nullable String displayName,
            @Nullable String email,
            @Nullable String password,
            @Nullable String confirmPassword
    ) {
        String validationError = ValidationUtils.validateRegistration(
                displayName, email, password, confirmPassword
        );
        if (validationError != null) {
            registerState.setValue(Resource.error(validationError, null));
            return;
        }

        String cleanName = displayName.trim();
        registerState.setValue(Resource.loading());
        authRepository.register(cleanName, email.trim(), password, new AuthRepository.AuthCallback() {
            @Override
            public void onSuccess(@NonNull FirebaseUser user) {
                registerState.setValue(Resource.success(
                        new AuthNavigationResult(Destination.PROFILE_SETUP, cleanName)
                ));
            }

            @Override
            public void onError(@NonNull String errorMessage) {
                registerState.setValue(Resource.error(errorMessage, null));
            }
        });
    }

    public void logout() {
        authRepository.logout();
    }

    private void resolveDestinationForUser(
            @NonNull FirebaseUser user,
            @NonNull MutableLiveData<Resource<AuthNavigationResult>> targetLiveData
    ) {
        userRepository.getCurrentUserProfile(new UserRepository.ProfileCallback() {
            @Override
            public void onSuccess(@Nullable UserProfile profile) {
                if (profile != null && profile.isProfileCompleted()) {
                    targetLiveData.setValue(Resource.success(
                            new AuthNavigationResult(
                                    Destination.DASHBOARD,
                                    profile.getDisplayName()
                            )
                    ));
                } else {
                    targetLiveData.setValue(Resource.success(
                            new AuthNavigationResult(
                                    Destination.PROFILE_SETUP,
                                    user.getDisplayName()
                            )
                    ));
                }
            }

            @Override
            public void onError(@NonNull String errorMessage) {
                targetLiveData.setValue(Resource.error(errorMessage, null));
            }
        });
    }
}
