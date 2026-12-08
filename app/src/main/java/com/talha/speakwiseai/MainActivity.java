package com.talha.speakwiseai;

import android.content.Intent;
import android.os.Bundle;
import android.view.View;

import androidx.activity.EdgeToEdge;
import androidx.annotation.NonNull;
import androidx.appcompat.app.AppCompatActivity;
import androidx.core.content.ContextCompat;
import androidx.core.graphics.Insets;
import androidx.core.view.ViewCompat;
import androidx.core.view.WindowInsetsCompat;
import androidx.lifecycle.ViewModelProvider;

import com.talha.speakwiseai.data.audio.WavAudioRecorder;
import com.talha.speakwiseai.data.model.LearningTier;
import com.talha.speakwiseai.data.model.UserProfile;
import com.talha.speakwiseai.databinding.ActivityMainBinding;
import com.talha.speakwiseai.ui.auth.LoginActivity;
import com.talha.speakwiseai.ui.conversation.TopicSelectionActivity;
import com.talha.speakwiseai.ui.history.SessionHistoryActivity;
import com.talha.speakwiseai.ui.profile.ProfileSetupActivity;
import com.talha.speakwiseai.ui.profile.ProfileViewModel;
import com.talha.speakwiseai.util.Resource;

import java.util.Locale;

/**
 * Authenticated Learner Dashboard displaying persisted user profile details,
 * SpeakWise Learning Tier hero card, speaking goal, and account actions.
 */
public class MainActivity extends AppCompatActivity {

    private ActivityMainBinding binding;
    private ProfileViewModel profileViewModel;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        EdgeToEdge.enable(this);
        binding = ActivityMainBinding.inflate(getLayoutInflater());
        setContentView(binding.getRoot());

        ViewCompat.setOnApplyWindowInsetsListener(binding.main, (v, insets) -> {
            Insets systemBars = insets.getInsets(WindowInsetsCompat.Type.systemBars());
            v.setPadding(systemBars.left, systemBars.top, systemBars.right, systemBars.bottom);
            return insets;
        });

        if (savedInstanceState == null) {
            WavAudioRecorder.cleanupOrphanedFiles(getCacheDir());
        }

        profileViewModel = new ViewModelProvider(this).get(ProfileViewModel.class);
        if (!profileViewModel.isUserSignedIn()) {
            redirectToLogin();
            return;
        }

        String authEmail = profileViewModel.getCurrentUserEmail();
        if (authEmail != null) {
            binding.tvUserEmail.setText(authEmail);
        }

        setupListeners();
        observeViewModel();
    }

    @Override
    protected void onStart() {
        super.onStart();
        if (!profileViewModel.isUserSignedIn()) {
            redirectToLogin();
        }
    }

    @Override
    protected void onResume() {
        super.onResume();
        if (profileViewModel.isUserSignedIn()) {
            profileViewModel.loadUserProfile();
        }
    }

    private void setupListeners() {
        binding.btnStartSpeakingPractice.setOnClickListener(v -> {
            Intent intent = new Intent(this, TopicSelectionActivity.class);
            startActivity(intent);
        });

        binding.btnSessionHistory.setOnClickListener(v -> {
            Intent intent = new Intent(this, SessionHistoryActivity.class);
            startActivity(intent);
        });

        binding.btnEditProfile.setOnClickListener(v -> {
            Intent intent = new Intent(this, ProfileSetupActivity.class);
            intent.putExtra(ProfileSetupActivity.EXTRA_IS_EDIT_MODE, true);
            startActivity(intent);
        });

        binding.btnRefreshProfile.setOnClickListener(v -> profileViewModel.loadUserProfile());

        binding.btnLogout.setOnClickListener(v -> {
            profileViewModel.logout();
            redirectToLogin();
        });
    }

    private void observeViewModel() {
        profileViewModel.getProfileState().observe(this, resource -> {
            if (resource == null) {
                return;
            }
            boolean isLoading = resource.getStatus() == Resource.Status.LOADING;
            binding.progressDashboard.setVisibility(isLoading ? View.VISIBLE : View.GONE);

            if (resource.getData() != null) {
                bindUserProfile(resource.getData());
            }

            if (resource.getStatus() == Resource.Status.SUCCESS) {
                binding.tvDashboardError.setVisibility(View.GONE);
                if (resource.getData() == null || !resource.getData().isProfileCompleted()) {
                    Intent setupIntent = new Intent(this, ProfileSetupActivity.class);
                    setupIntent.putExtra(ProfileSetupActivity.EXTRA_IS_EDIT_MODE, false);
                    setupIntent.addFlags(
                            Intent.FLAG_ACTIVITY_NEW_TASK | Intent.FLAG_ACTIVITY_CLEAR_TASK
                    );
                    startActivity(setupIntent);
                    finish();
                }
            } else if (resource.getStatus() == Resource.Status.ERROR) {
                String message = resource.getMessage();
                if (message != null && !message.trim().isEmpty()) {
                    binding.tvDashboardError.setText(message);
                    binding.tvDashboardError.setVisibility(View.VISIBLE);
                }
            }
        });
    }

    private void bindUserProfile(@NonNull UserProfile profile) {
        String name = profile.getDisplayName();
        if (name != null && !name.trim().isEmpty()) {
            String trimmedName = name.trim();
            binding.tvWelcomeUser.setText(
                    getString(R.string.dashboard_welcome_format, trimmedName)
            );
            binding.tvProfileFullName.setText(trimmedName);
            binding.tvUserInitial.setText(
                    String.valueOf(trimmedName.charAt(0)).toUpperCase(Locale.US)
            );
        } else {
            binding.tvWelcomeUser.setText(R.string.dashboard_welcome_default);
            binding.tvProfileFullName.setText(R.string.dashboard_welcome_default);
            binding.tvUserInitial.setText("L");
        }

        if (profile.getEmail() != null && !profile.getEmail().isEmpty()) {
            binding.tvUserEmail.setText(profile.getEmail());
        }

        LearningTier tier = profile.getLearningTierEnum();
        binding.tvCurrentTierName.setText(tier.getDisplayName());
        binding.tvCurrentTierBadge.setText(
                getString(R.string.dashboard_score_band_format, tier.getScoreBandText())
        );
        binding.tvCurrentTierDescription.setText(tier.getDescription());
        updateTierProgressSegments(tier);

        String goal = profile.getSpeakingGoal();
        if (goal != null && !goal.trim().isEmpty()) {
            binding.tvSpeakingGoalValue.setText(goal.trim());
            binding.tvSpeakingGoalValue.setTextColor(
                    ContextCompat.getColor(this, R.color.sw_text_primary)
            );
        } else {
            binding.tvSpeakingGoalValue.setText(R.string.dashboard_goal_empty);
            binding.tvSpeakingGoalValue.setTextColor(
                    ContextCompat.getColor(this, R.color.sw_text_muted)
            );
        }
    }

    private void updateTierProgressSegments(@NonNull LearningTier tier) {
        int activeCount = tier.ordinal() + 1;
        binding.tierSegment1.setBackgroundResource(
                activeCount >= 1
                        ? R.drawable.bg_tier_segment_active
                        : R.drawable.bg_tier_segment_inactive
        );
        binding.tierSegment2.setBackgroundResource(
                activeCount >= 2
                        ? R.drawable.bg_tier_segment_active
                        : R.drawable.bg_tier_segment_inactive
        );
        binding.tierSegment3.setBackgroundResource(
                activeCount >= 3
                        ? R.drawable.bg_tier_segment_active
                        : R.drawable.bg_tier_segment_inactive
        );
        binding.tierSegment4.setBackgroundResource(
                activeCount >= 4
                        ? R.drawable.bg_tier_segment_active
                        : R.drawable.bg_tier_segment_inactive
        );
    }

    private void redirectToLogin() {
        Intent intent = new Intent(this, LoginActivity.class);
        intent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK | Intent.FLAG_ACTIVITY_CLEAR_TASK);
        startActivity(intent);
        finish();
    }
}
