package com.talha.speakwiseai.ui.profile;

import android.content.Intent;
import android.os.Bundle;
import android.util.TypedValue;
import android.view.View;
import android.widget.Toast;

import androidx.activity.EdgeToEdge;
import androidx.annotation.NonNull;
import androidx.appcompat.app.AppCompatActivity;
import androidx.core.graphics.Insets;
import androidx.core.view.ViewCompat;
import androidx.core.view.WindowInsetsCompat;
import androidx.lifecycle.ViewModelProvider;

import com.google.android.material.card.MaterialCardView;
import com.talha.speakwiseai.MainActivity;
import com.talha.speakwiseai.R;
import com.talha.speakwiseai.data.model.LearningTier;
import com.talha.speakwiseai.data.model.UserProfile;
import com.talha.speakwiseai.databinding.ActivityProfileSetupBinding;
import com.talha.speakwiseai.ui.auth.LoginActivity;
import com.talha.speakwiseai.util.Resource;

/**
 * Activity used for both first-time learner profile setup and editing an existing profile
 * and SpeakWise Learning Tier in Cloud Firestore.
 */
public class ProfileSetupActivity extends AppCompatActivity {

    public static final String EXTRA_IS_EDIT_MODE = "extra_is_edit_mode";
    public static final String EXTRA_PREFILL_NAME = "extra_prefill_name";

    private ActivityProfileSetupBinding binding;
    private ProfileViewModel profileViewModel;
    private boolean isEditMode = false;
    private LearningTier selectedTier = LearningTier.FOUNDATION;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        EdgeToEdge.enable(this);
        binding = ActivityProfileSetupBinding.inflate(getLayoutInflater());
        setContentView(binding.getRoot());

        ViewCompat.setOnApplyWindowInsetsListener(binding.profileSetupRoot, (v, insets) -> {
            Insets bars = insets.getInsets(
                    WindowInsetsCompat.Type.systemBars() | WindowInsetsCompat.Type.ime()
            );
            v.setPadding(bars.left, bars.top, bars.right, bars.bottom);
            return insets;
        });

        profileViewModel = new ViewModelProvider(this).get(ProfileViewModel.class);
        if (!profileViewModel.isUserSignedIn()) {
            redirectToLogin();
            return;
        }

        isEditMode = getIntent().getBooleanExtra(EXTRA_IS_EDIT_MODE, false);
        configureModeUi();
        setupTierSelectionCards();
        setupActionListeners();
        observeViewModel();

        if (savedInstanceState == null) {
            String prefillName = getIntent().getStringExtra(EXTRA_PREFILL_NAME);
            if (prefillName == null || prefillName.trim().isEmpty()) {
                prefillName = profileViewModel.getCurrentAuthDisplayName();
            }
            if (prefillName != null && !prefillName.trim().isEmpty()) {
                binding.etProfileName.setText(prefillName.trim());
            }
            updateTierSelectionUi(LearningTier.FOUNDATION);
            profileViewModel.loadUserProfile();
        }
    }

    private void configureModeUi() {
        if (isEditMode) {
            binding.btnBackSetup.setVisibility(View.VISIBLE);
            binding.tvSetupBadge.setText(R.string.profile_edit_badge);
            binding.tvSetupHeader.setText(R.string.profile_edit_title);
            binding.tvSetupSubtitle.setText(R.string.profile_edit_subtitle);
            binding.btnSaveProfile.setText(R.string.btn_save_changes);
            binding.btnSecondaryAction.setText(R.string.btn_cancel);
        } else {
            binding.btnBackSetup.setVisibility(View.GONE);
            binding.tvSetupBadge.setText(R.string.profile_setup_step_badge);
            binding.tvSetupHeader.setText(R.string.profile_setup_title);
            binding.tvSetupSubtitle.setText(R.string.profile_setup_subtitle);
            binding.btnSaveProfile.setText(R.string.btn_complete_setup);
            binding.btnSecondaryAction.setText(R.string.btn_sign_out_switch);
        }
    }

    private void setupTierSelectionCards() {
        binding.cardTierFoundation.setOnClickListener(
                v -> updateTierSelectionUi(LearningTier.FOUNDATION)
        );
        binding.cardTierDeveloping.setOnClickListener(
                v -> updateTierSelectionUi(LearningTier.DEVELOPING)
        );
        binding.cardTierCompetent.setOnClickListener(
                v -> updateTierSelectionUi(LearningTier.COMPETENT)
        );
        binding.cardTierAdvanced.setOnClickListener(
                v -> updateTierSelectionUi(LearningTier.ADVANCED)
        );
    }

    private void updateTierSelectionUi(@NonNull LearningTier tier) {
        this.selectedTier = tier;
        applyCardCheckedState(binding.cardTierFoundation, tier == LearningTier.FOUNDATION);
        applyCardCheckedState(binding.cardTierDeveloping, tier == LearningTier.DEVELOPING);
        applyCardCheckedState(binding.cardTierCompetent, tier == LearningTier.COMPETENT);
        applyCardCheckedState(binding.cardTierAdvanced, tier == LearningTier.ADVANCED);
    }

    private void applyCardCheckedState(@NonNull MaterialCardView card, boolean isSelected) {
        card.setChecked(isSelected);
        float strokeDp = isSelected ? 2.25f : 1.0f;
        int strokePx = Math.round(TypedValue.applyDimension(
                TypedValue.COMPLEX_UNIT_DIP,
                strokeDp,
                getResources().getDisplayMetrics()
        ));
        card.setStrokeWidth(strokePx);
    }

    private void setupActionListeners() {
        binding.btnBackSetup.setOnClickListener(v -> finish());

        binding.btnSaveProfile.setOnClickListener(v -> {
            binding.tvSetupError.setVisibility(View.GONE);
            String name = binding.etProfileName.getText() != null
                    ? binding.etProfileName.getText().toString()
                    : "";
            String goal = binding.etSpeakingGoal.getText() != null
                    ? binding.etSpeakingGoal.getText().toString()
                    : "";
            profileViewModel.saveUserProfile(name, goal, selectedTier);
        });

        binding.btnSecondaryAction.setOnClickListener(v -> {
            if (isEditMode) {
                finish();
            } else {
                profileViewModel.logout();
                redirectToLogin();
            }
        });
    }

    private void observeViewModel() {
        profileViewModel.getProfileState().observe(this, resource -> {
            if (resource == null) {
                return;
            }
            if (resource.getStatus() == Resource.Status.SUCCESS && resource.getData() != null) {
                populateExistingProfile(resource.getData());
            }
        });

        profileViewModel.getSaveProfileState().observe(this, resource -> {
            if (resource == null) {
                return;
            }
            boolean isSaving = resource.getStatus() == Resource.Status.LOADING;
            setSavingState(isSaving);

            if (resource.getStatus() == Resource.Status.SUCCESS && resource.getData() != null) {
                Toast.makeText(this, R.string.profile_saved_toast, Toast.LENGTH_SHORT).show();
                if (isEditMode) {
                    finish();
                } else {
                    Intent intent = new Intent(this, MainActivity.class);
                    intent.addFlags(
                            Intent.FLAG_ACTIVITY_NEW_TASK | Intent.FLAG_ACTIVITY_CLEAR_TASK
                    );
                    startActivity(intent);
                    finish();
                }
            } else if (resource.getStatus() == Resource.Status.ERROR) {
                String message = resource.getMessage();
                if (message != null && !message.trim().isEmpty()) {
                    binding.tvSetupError.setText(message);
                    binding.tvSetupError.setVisibility(View.VISIBLE);
                }
            }
        });
    }

    private void populateExistingProfile(@NonNull UserProfile profile) {
        if (profile.getDisplayName() != null && !profile.getDisplayName().trim().isEmpty()) {
            binding.etProfileName.setText(profile.getDisplayName());
        }
        if (profile.getSpeakingGoal() != null) {
            binding.etSpeakingGoal.setText(profile.getSpeakingGoal());
        }
        updateTierSelectionUi(profile.getLearningTierEnum());
    }

    private void setSavingState(boolean isSaving) {
        binding.progressProfileSave.setVisibility(isSaving ? View.VISIBLE : View.GONE);
        binding.btnSaveProfile.setEnabled(!isSaving);
        binding.btnSecondaryAction.setEnabled(!isSaving);
        binding.btnBackSetup.setEnabled(!isSaving);
        binding.etProfileName.setEnabled(!isSaving);
        binding.etSpeakingGoal.setEnabled(!isSaving);
        binding.cardTierFoundation.setEnabled(!isSaving);
        binding.cardTierDeveloping.setEnabled(!isSaving);
        binding.cardTierCompetent.setEnabled(!isSaving);
        binding.cardTierAdvanced.setEnabled(!isSaving);
    }

    private void redirectToLogin() {
        Intent intent = new Intent(this, LoginActivity.class);
        intent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK | Intent.FLAG_ACTIVITY_CLEAR_TASK);
        startActivity(intent);
        finish();
    }
}
