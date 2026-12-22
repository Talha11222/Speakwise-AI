package com.talha.speakwiseai;

import android.content.Intent;
import android.os.Bundle;
import android.view.View;
import android.widget.TextView;

import androidx.activity.EdgeToEdge;
import androidx.annotation.NonNull;
import androidx.annotation.Nullable;
import androidx.appcompat.app.AppCompatActivity;
import androidx.core.content.ContextCompat;
import androidx.core.graphics.Insets;
import androidx.core.view.ViewCompat;
import androidx.core.view.WindowInsetsCompat;
import androidx.lifecycle.ViewModelProvider;
import androidx.recyclerview.widget.LinearLayoutManager;
import androidx.recyclerview.widget.RecyclerView;

import com.google.android.material.bottomsheet.BottomSheetDialog;
import com.talha.speakwiseai.data.audio.WavAudioRecorder;
import com.talha.speakwiseai.data.model.LearningTier;
import com.talha.speakwiseai.data.model.UserProfile;
import com.talha.speakwiseai.data.remote.api.dto.WordOfFiveHoursResponseDto;
import com.talha.speakwiseai.data.repository.VocabularyRepository;
import com.talha.speakwiseai.databinding.ActivityMainBinding;
import com.talha.speakwiseai.ui.auth.LoginActivity;
import com.talha.speakwiseai.ui.conversation.TopicSelectionActivity;
import com.talha.speakwiseai.ui.history.SessionHistoryActivity;
import com.talha.speakwiseai.ui.profile.ProfileSetupActivity;
import com.talha.speakwiseai.ui.profile.ProfileViewModel;
import com.talha.speakwiseai.ui.vocabulary.LearntWordsAdapter;
import com.talha.speakwiseai.ui.vocabulary.WordOfFiveHoursFormatter;
import com.talha.speakwiseai.util.Resource;

import java.util.Locale;

/**
 * Authenticated Learner Dashboard displaying persisted user profile details,
 * SpeakWise Learning Tier hero card, speaking goal, and account actions.
 */
public class MainActivity extends AppCompatActivity {

    private ActivityMainBinding binding;
    private ProfileViewModel profileViewModel;
    private VocabularyRepository vocabularyRepository;
    @Nullable
    private VocabularyRepository.RequestHandle vocabRequestHandle;
    @Nullable
    private WordOfFiveHoursResponseDto currentWordData;
    private boolean isAcknowledgingWord = false;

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
        vocabularyRepository = new VocabularyRepository();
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
            loadWordOfFiveHours();
        }
    }

    @Override
    protected void onDestroy() {
        if (vocabRequestHandle != null) {
            vocabRequestHandle.cancel();
            vocabRequestHandle = null;
        }
        super.onDestroy();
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

        binding.btnRefreshProfile.setOnClickListener(v -> {
            profileViewModel.loadUserProfile();
            loadWordOfFiveHours();
        });

        binding.btnRetryWord.setOnClickListener(v -> loadWordOfFiveHours());
        binding.btnAcknowledgeWord.setOnClickListener(v -> acknowledgeCurrentWord());
        binding.btnViewLearntWords.setOnClickListener(v -> showLearntWordsBottomSheet());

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

    private void loadWordOfFiveHours() {
        if (vocabularyRepository == null) {
            return;
        }
        if (vocabRequestHandle != null) {
            vocabRequestHandle.cancel();
        }
        if (currentWordData == null) {
            binding.layoutWordLoading.setVisibility(View.VISIBLE);
            binding.layoutWordError.setVisibility(View.GONE);
            binding.layoutWordContent.setVisibility(View.GONE);
        }
        vocabRequestHandle = vocabularyRepository.getWordOfFiveHours(
                new VocabularyRepository.ResultCallback() {
                    @Override
                    public void onSuccess(@NonNull WordOfFiveHoursResponseDto data) {
                        runOnUiThread(() -> {
                            if (isFinishing() || isDestroyed()) {
                                return;
                            }
                            currentWordData = data;
                            bindWordOfFiveHours(data);
                        });
                    }

                    @Override
                    public void onError(@NonNull String message) {
                        runOnUiThread(() -> {
                            if (isFinishing() || isDestroyed()) {
                                return;
                            }
                            binding.layoutWordLoading.setVisibility(View.GONE);
                            if (currentWordData == null) {
                                binding.layoutWordContent.setVisibility(View.GONE);
                                binding.layoutWordError.setVisibility(View.VISIBLE);
                                binding.tvWordErrorText.setText(message);
                            }
                        });
                    }
                }
        );
    }

    private void acknowledgeCurrentWord() {
        if (currentWordData == null || currentWordData.isAcknowledged() || isAcknowledgingWord) {
            return;
        }
        isAcknowledgingWord = true;
        binding.btnAcknowledgeWord.setEnabled(false);
        binding.btnAcknowledgeWord.setText(R.string.vocab_btn_saving);

        if (vocabRequestHandle != null) {
            vocabRequestHandle.cancel();
        }
        vocabRequestHandle = vocabularyRepository.acknowledgeWordOfFiveHours(
                currentWordData.getSlotId(),
                currentWordData.getWord(),
                new VocabularyRepository.ResultCallback() {
                    @Override
                    public void onSuccess(@NonNull WordOfFiveHoursResponseDto data) {
                        runOnUiThread(() -> {
                            isAcknowledgingWord = false;
                            if (isFinishing() || isDestroyed()) {
                                return;
                            }
                            currentWordData = data;
                            bindWordOfFiveHours(data);
                        });
                    }

                    @Override
                    public void onError(@NonNull String message) {
                        runOnUiThread(() -> {
                            isAcknowledgingWord = false;
                            if (isFinishing() || isDestroyed()) {
                                return;
                            }
                            if (currentWordData != null) {
                                bindWordOfFiveHours(currentWordData);
                            }
                        });
                    }
                }
        );
    }

    private void bindWordOfFiveHours(@NonNull WordOfFiveHoursResponseDto data) {
        binding.layoutWordLoading.setVisibility(View.GONE);
        binding.layoutWordError.setVisibility(View.GONE);
        binding.layoutWordContent.setVisibility(View.VISIBLE);

        binding.tvWordCountdownPill.setText(
                WordOfFiveHoursFormatter.formatCountdown(data.getSecondsUntilNext())
        );
        binding.tvWordCountdownPill.setVisibility(View.VISIBLE);

        binding.tvWordTitle.setText(data.getWord());
        String meta = WordOfFiveHoursFormatter.formatMeta(
                data.getPhonetic(),
                data.getPartOfSpeech()
        );
        if (!meta.isEmpty()) {
            binding.tvWordMeta.setText(meta);
            binding.tvWordMeta.setVisibility(View.VISIBLE);
        } else {
            binding.tvWordMeta.setVisibility(View.GONE);
        }

        binding.tvWordDefinition.setText(data.getDefinition());
        if (!data.getExample().isEmpty()) {
            binding.tvWordExample.setText("\"" + data.getExample() + "\"");
            binding.tvWordExample.setVisibility(View.VISIBLE);
        } else {
            binding.tvWordExample.setVisibility(View.GONE);
        }

        if (data.isAcknowledged()) {
            binding.btnAcknowledgeWord.setText(R.string.vocab_btn_learnt);
            binding.btnAcknowledgeWord.setEnabled(false);
        } else {
            binding.btnAcknowledgeWord.setText(R.string.vocab_btn_mark_seen);
            binding.btnAcknowledgeWord.setEnabled(!isAcknowledgingWord);
        }

        binding.btnViewLearntWords.setText(
                WordOfFiveHoursFormatter.formatLearntButtonLabel(data.getLearntWordsCount())
        );
    }

    private void showLearntWordsBottomSheet() {
        BottomSheetDialog dialog = new BottomSheetDialog(this);
        View sheetView = getLayoutInflater().inflate(R.layout.dialog_learnt_words, null);
        dialog.setContentView(sheetView);

        TextView tvCountBadge = sheetView.findViewById(R.id.tvLearntWordsCountBadge);
        TextView tvEmpty = sheetView.findViewById(R.id.tvLearntWordsEmpty);
        RecyclerView rvLearnt = sheetView.findViewById(R.id.rvLearntWords);

        int count = currentWordData != null ? currentWordData.getLearntWordsCount() : 0;
        tvCountBadge.setText(String.valueOf(count));

        if (currentWordData == null || currentWordData.getLearntWords().isEmpty()) {
            tvEmpty.setVisibility(View.VISIBLE);
            rvLearnt.setVisibility(View.GONE);
        } else {
            tvEmpty.setVisibility(View.GONE);
            rvLearnt.setVisibility(View.VISIBLE);
            rvLearnt.setLayoutManager(new LinearLayoutManager(this));
            LearntWordsAdapter adapter = new LearntWordsAdapter();
            adapter.submitList(currentWordData.getLearntWords());
            rvLearnt.setAdapter(adapter);
        }
        dialog.show();
    }
}
