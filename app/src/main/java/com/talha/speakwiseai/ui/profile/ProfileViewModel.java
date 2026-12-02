package com.talha.speakwiseai.ui.profile;

import androidx.annotation.NonNull;
import androidx.annotation.Nullable;
import androidx.lifecycle.LiveData;
import androidx.lifecycle.MutableLiveData;
import androidx.lifecycle.ViewModel;

import com.google.firebase.auth.FirebaseUser;
import com.talha.speakwiseai.data.model.LearningTier;
import com.talha.speakwiseai.data.model.UserProfile;
import com.talha.speakwiseai.data.repository.AuthRepository;
import com.talha.speakwiseai.data.repository.UserRepository;
import com.talha.speakwiseai.util.Resource;
import com.talha.speakwiseai.util.ValidationUtils;

/**
 * ViewModel managing retrieval and updates of the authenticated user's profile and learning tier.
 */
public class ProfileViewModel extends ViewModel {

    private final AuthRepository authRepository;
    private final UserRepository userRepository;

    private final MutableLiveData<Resource<UserProfile>> profileState = new MutableLiveData<>();
    private final MutableLiveData<Resource<UserProfile>> saveProfileState = new MutableLiveData<>();

    public ProfileViewModel() {
        this(new AuthRepository(), new UserRepository());
    }

    public ProfileViewModel(
            @NonNull AuthRepository authRepository,
            @NonNull UserRepository userRepository
    ) {
        this.authRepository = authRepository;
        this.userRepository = userRepository;
    }

    public boolean isUserSignedIn() {
        return authRepository.isUserSignedIn();
    }

    @Nullable
    public String getCurrentUserEmail() {
        FirebaseUser user = authRepository.getCurrentUser();
        return user != null ? user.getEmail() : null;
    }

    @Nullable
    public String getCurrentAuthDisplayName() {
        FirebaseUser user = authRepository.getCurrentUser();
        return user != null ? user.getDisplayName() : null;
    }

    public LiveData<Resource<UserProfile>> getProfileState() {
        return profileState;
    }

    public LiveData<Resource<UserProfile>> getSaveProfileState() {
        return saveProfileState;
    }

    public void loadUserProfile() {
        if (!authRepository.isUserSignedIn()) {
            profileState.setValue(Resource.error("Not signed in.", null));
            return;
        }

        UserProfile cached = profileState.getValue() != null
                ? profileState.getValue().getData()
                : null;
        profileState.setValue(Resource.loading(cached));

        userRepository.getCurrentUserProfile(new UserRepository.ProfileCallback() {
            @Override
            public void onSuccess(@Nullable UserProfile profile) {
                profileState.setValue(Resource.success(profile));
            }

            @Override
            public void onError(@NonNull String errorMessage) {
                profileState.setValue(Resource.error(errorMessage, cached));
            }
        });
    }

    public void saveUserProfile(
            @Nullable String displayName,
            @Nullable String speakingGoal,
            @Nullable LearningTier selectedTier
    ) {
        String validationError = ValidationUtils.validateProfileInput(
                displayName, speakingGoal, selectedTier
        );
        if (validationError != null) {
            saveProfileState.setValue(Resource.error(validationError, null));
            return;
        }

        saveProfileState.setValue(Resource.loading());
        userRepository.saveCurrentUserProfile(
                displayName.trim(),
                selectedTier,
                speakingGoal,
                new UserRepository.ProfileCallback() {
                    @Override
                    public void onSuccess(@Nullable UserProfile profile) {
                        saveProfileState.setValue(Resource.success(profile));
                        profileState.setValue(Resource.success(profile));
                    }

                    @Override
                    public void onError(@NonNull String errorMessage) {
                        saveProfileState.setValue(Resource.error(errorMessage, null));
                    }
                }
        );
    }

    public void logout() {
        authRepository.logout();
    }
}
