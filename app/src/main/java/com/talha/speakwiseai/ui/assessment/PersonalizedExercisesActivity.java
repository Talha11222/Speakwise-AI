package com.talha.speakwiseai.ui.assessment;

import android.Manifest;
import android.annotation.SuppressLint;
import android.content.Context;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.os.Bundle;
import android.view.View;

import androidx.activity.EdgeToEdge;
import androidx.activity.result.ActivityResultLauncher;
import androidx.activity.result.contract.ActivityResultContracts;
import androidx.annotation.NonNull;
import androidx.annotation.Nullable;
import androidx.appcompat.app.AppCompatActivity;
import androidx.core.content.ContextCompat;
import androidx.core.graphics.Insets;
import androidx.core.view.ViewCompat;
import androidx.core.view.WindowInsetsCompat;

import com.google.android.material.button.MaterialButton;
import com.google.firebase.auth.FirebaseAuth;
import com.talha.speakwiseai.R;
import com.talha.speakwiseai.data.audio.WavAudioHelper;
import com.talha.speakwiseai.data.audio.WavAudioRecorder;
import com.talha.speakwiseai.data.remote.api.dto.PersonalizedExerciseDto;
import com.talha.speakwiseai.data.remote.api.dto.PersonalizedExercisePlanResponseDto;
import com.talha.speakwiseai.data.remote.api.dto.SpeakingDrillEvaluationResponseDto;
import com.talha.speakwiseai.data.repository.AssessmentRepository;
import com.talha.speakwiseai.databinding.ActivityPersonalizedExercisesBinding;
import com.talha.speakwiseai.ui.auth.LoginActivity;

import java.io.File;
import java.util.List;

/**
 * Interactive personalized practice screen displaying targeted MCQ quick checks
 * and mic-recorded speaking drills generated from a completed session's report.
 */
public class PersonalizedExercisesActivity extends AppCompatActivity {

    public static final String EXTRA_SESSION_ID = "extra_exercises_session_id";
    private static final double MIN_RECORDING_DURATION_SEC = 1.0;

    private ActivityPersonalizedExercisesBinding binding;
    private AssessmentRepository repository;
    private WavAudioRecorder audioRecorder;

    @Nullable
    private AssessmentRepository.RequestHandle activeHandle;
    @Nullable
    private AssessmentRepository.RequestHandle evalHandle;
    @Nullable
    private File activeTempWavFile;
    @Nullable
    private String sessionId;
    @Nullable
    private PersonalizedExercisePlanResponseDto currentPlan;

    private int currentIndex = 0;
    private int mcqTotalCount = 0;
    private int mcqCorrectCount = 0;
    private int speakingTotalCount = 0;
    private int speakingPassedCount = 0;
    private boolean currentMcqAnswered = false;
    private boolean currentSpeakingPassed = false;
    private boolean isEvaluatingSpeaking = false;

    private final ActivityResultLauncher<String> micPermissionLauncher =
            registerForActivityResult(
                    new ActivityResultContracts.RequestPermission(),
                    granted -> {
                        if (granted) {
                            startSpeakingRecording();
                        } else {
                            showSpeakingError(getString(R.string.exercises_mic_permission_denied));
                        }
                    }
            );

    @NonNull
    public static Intent createIntent(@NonNull Context context, @NonNull String sessionId) {
        Intent intent = new Intent(context, PersonalizedExercisesActivity.class);
        intent.putExtra(EXTRA_SESSION_ID, sessionId.trim());
        return intent;
    }

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);

        if (FirebaseAuth.getInstance().getCurrentUser() == null) {
            redirectToLogin();
            return;
        }

        sessionId = getIntent() != null ? getIntent().getStringExtra(EXTRA_SESSION_ID) : null;
        if (sessionId == null || sessionId.trim().isEmpty()) {
            finish();
            return;
        }

        EdgeToEdge.enable(this);
        binding = ActivityPersonalizedExercisesBinding.inflate(getLayoutInflater());
        setContentView(binding.getRoot());

        ViewCompat.setOnApplyWindowInsetsListener(binding.personalizedExercisesRoot, (v, insets) -> {
            Insets systemBars = insets.getInsets(WindowInsetsCompat.Type.systemBars());
            v.setPadding(systemBars.left, systemBars.top, systemBars.right, systemBars.bottom);
            return insets;
        });

        repository = new AssessmentRepository();
        audioRecorder = new WavAudioRecorder(getCacheDir());
        setupListeners();
        loadExercises();
    }

    @Override
    protected void onStop() {
        stopRecorderAndCleanupTempFile();
        super.onStop();
    }

    @Override
    protected void onDestroy() {
        if (activeHandle != null) {
            activeHandle.cancel();
            activeHandle = null;
        }
        if (evalHandle != null) {
            evalHandle.cancel();
            evalHandle = null;
        }
        stopRecorderAndCleanupTempFile();
        if (audioRecorder != null) {
            audioRecorder.release();
        }
        super.onDestroy();
    }

    private void setupListeners() {
        binding.btnBackExercises.setOnClickListener(v -> finish());
        binding.btnBackToReport.setOnClickListener(v -> finish());
        binding.btnExercisesRetry.setOnClickListener(v -> loadExercises());
        binding.btnPracticeAgain.setOnClickListener(v -> restartPractice());
        binding.btnNextExercise.setOnClickListener(v -> advanceExercise());
        binding.btnRecordSpeaking.setOnClickListener(v -> onRecordSpeakingClicked());

        MaterialButton[] optionButtons = getOptionButtons();
        for (int i = 0; i < optionButtons.length; i++) {
            final int optionIdx = i;
            optionButtons[i].setOnClickListener(v -> onMcqOptionSelected(optionIdx));
        }
    }

    private void loadExercises() {
        if (sessionId == null) {
            return;
        }
        if (activeHandle != null) {
            activeHandle.cancel();
        }
        showLoadingState();
        activeHandle = repository.getPersonalizedExercises(sessionId, result -> runOnUiThread(() -> {
            if (isFinishing() || isDestroyed()) {
                return;
            }
            if (result.isSuccess() && result.getData() != null) {
                currentPlan = result.getData();
                restartPractice();
            } else {
                String msg = result.getMessage() != null
                        ? result.getMessage()
                        : getString(R.string.exercises_error_default);
                showErrorState(msg);
            }
        }));
    }

    private void restartPractice() {
        if (currentPlan == null || currentPlan.getExercises().isEmpty()) {
            showErrorState(getString(R.string.exercises_error_default));
            return;
        }
        stopRecorderAndCleanupTempFile();
        currentIndex = 0;
        mcqTotalCount = 0;
        mcqCorrectCount = 0;
        speakingTotalCount = 0;
        speakingPassedCount = 0;
        renderCurrentExercise();
    }

    private void showLoadingState() {
        binding.cardExercisesLoading.setVisibility(View.VISIBLE);
        binding.cardExercisesError.setVisibility(View.GONE);
        binding.layoutActivePractice.setVisibility(View.GONE);
        binding.cardExercisesCompleted.setVisibility(View.GONE);
    }

    private void showErrorState(@NonNull String message) {
        binding.cardExercisesLoading.setVisibility(View.GONE);
        binding.cardExercisesError.setVisibility(View.VISIBLE);
        binding.layoutActivePractice.setVisibility(View.GONE);
        binding.cardExercisesCompleted.setVisibility(View.GONE);
        binding.tvExercisesErrorMessage.setText(message);
    }

    private void renderCurrentExercise() {
        if (currentPlan == null) {
            return;
        }
        List<PersonalizedExerciseDto> exercises = currentPlan.getExercises();
        if (currentIndex >= exercises.size()) {
            showCompletedState();
            return;
        }

        stopRecorderAndCleanupTempFile();
        if (evalHandle != null) {
            evalHandle.cancel();
            evalHandle = null;
        }
        isEvaluatingSpeaking = false;

        binding.cardExercisesLoading.setVisibility(View.GONE);
        binding.cardExercisesError.setVisibility(View.GONE);
        binding.layoutActivePractice.setVisibility(View.VISIBLE);
        binding.cardExercisesCompleted.setVisibility(View.GONE);

        binding.tvPlanFocusBadge.setText(PersonalizedExerciseFormatter.formatFocusHeader(
                currentPlan.getPrimaryFocusDimension(),
                currentPlan.getSecondaryFocusDimension()
        ));
        binding.tvExerciseProgress.setText(
                PersonalizedExerciseFormatter.formatProgressLabel(currentIndex, exercises.size())
        );
        binding.tvPlanSummary.setText(
                currentPlan.getPlanSummary() != null ? currentPlan.getPlanSummary() : ""
        );

        PersonalizedExerciseDto exercise = exercises.get(currentIndex);
        binding.tvExerciseDimensionBadge.setText(
                PersonalizedExerciseFormatter.formatDimensionLabel(exercise.getTargetDimension())
        );
        binding.tvExerciseTypeBadge.setText(
                PersonalizedExerciseFormatter.formatExerciseTypeLabel(exercise.getExerciseType())
        );
        binding.tvExerciseTitle.setText(exercise.getTitle() != null ? exercise.getTitle() : "");
        binding.tvExerciseFocusReason.setText(
                exercise.getFocusReason() != null ? exercise.getFocusReason() : ""
        );
        binding.tvExerciseInstruction.setText(
                exercise.getInstruction() != null ? exercise.getInstruction() : ""
        );
        binding.tvExercisePrompt.setText(exercise.getPrompt() != null ? exercise.getPrompt() : "");

        String targets = PersonalizedExerciseFormatter.formatTargetsLine(exercise.getPracticeTargets());
        if (targets != null) {
            binding.tvPracticeTargetsBody.setText(targets);
            binding.layoutPracticeTargets.setVisibility(View.VISIBLE);
        } else {
            binding.layoutPracticeTargets.setVisibility(View.GONE);
        }

        boolean isLast = (currentIndex == exercises.size() - 1);
        boolean isMcq = PersonalizedExerciseFormatter.TYPE_MULTIPLE_CHOICE.equalsIgnoreCase(
                exercise.getExerciseType() != null ? exercise.getExerciseType().trim() : ""
        );

        if (isMcq && !exercise.getOptions().isEmpty()) {
            currentMcqAnswered = false;
            binding.layoutSpeakingControls.setVisibility(View.GONE);
            binding.layoutMcqOptions.setVisibility(View.VISIBLE);
            binding.cardExerciseFeedback.setVisibility(View.GONE);
            binding.btnNextExercise.setEnabled(false);
            binding.btnNextExercise.setText(
                    isLast ? R.string.exercises_btn_finish : R.string.exercises_btn_next
            );

            MaterialButton[] optionButtons = getOptionButtons();
            List<String> options = exercise.getOptions();
            for (int i = 0; i < optionButtons.length; i++) {
                if (i < options.size()) {
                    optionButtons[i].setVisibility(View.VISIBLE);
                    optionButtons[i].setEnabled(true);
                    optionButtons[i].setText(options.get(i));
                    optionButtons[i].setTextColor(ContextCompat.getColor(this, R.color.sw_text_primary));
                } else {
                    optionButtons[i].setVisibility(View.GONE);
                }
            }
        } else {
            currentMcqAnswered = true;
            currentSpeakingPassed = false;
            binding.layoutMcqOptions.setVisibility(View.GONE);
            binding.layoutSpeakingControls.setVisibility(View.VISIBLE);
            resetSpeakingControlsUi();

            binding.cardExerciseFeedback.setVisibility(View.VISIBLE);
            binding.tvExerciseFeedbackTitle.setText(R.string.exercises_coaching_tip_title);
            binding.tvExerciseFeedbackTitle.setTextColor(ContextCompat.getColor(this, R.color.sw_primary));
            binding.tvExerciseFeedbackBody.setText(
                    exercise.getExplanation() != null ? exercise.getExplanation() : ""
            );
            binding.btnNextExercise.setEnabled(true);
            binding.btnNextExercise.setText(
                    isLast ? R.string.exercises_btn_finish : R.string.exercises_btn_mark_practiced
            );
        }
    }

    private void resetSpeakingControlsUi() {
        binding.btnRecordSpeaking.setEnabled(true);
        binding.btnRecordSpeaking.setText(R.string.exercises_btn_record_answer);
        binding.tvRecordingTimer.setVisibility(View.GONE);
        binding.layoutSpeakingEvaluating.setVisibility(View.GONE);
        binding.tvSpeakingError.setVisibility(View.GONE);
        binding.cardSpeakingResult.setVisibility(View.GONE);
    }

    private void onRecordSpeakingClicked() {
        if (isEvaluatingSpeaking) {
            return;
        }
        if (audioRecorder.isRecording()) {
            audioRecorder.stopAndFinalize();
            binding.btnRecordSpeaking.setEnabled(false);
            return;
        }
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO)
                == PackageManager.PERMISSION_GRANTED) {
            startSpeakingRecording();
        } else {
            micPermissionLauncher.launch(Manifest.permission.RECORD_AUDIO);
        }
    }

    @SuppressLint("MissingPermission")
    private void startSpeakingRecording() {
        if (audioRecorder.isRecording() || isEvaluatingSpeaking) {
            return;
        }
        binding.tvSpeakingError.setVisibility(View.GONE);

        boolean started = audioRecorder.startRecording(new WavAudioRecorder.RecordingListener() {
            @Override
            public void onRecordingStarted() {
                if (isFinishing() || isDestroyed()) {
                    return;
                }
                binding.btnRecordSpeaking.setEnabled(true);
                binding.btnRecordSpeaking.setText(R.string.exercises_btn_stop_and_check);
                binding.tvRecordingTimer.setText(PersonalizedExerciseFormatter.formatRecordingTimer(0L));
                binding.tvRecordingTimer.setVisibility(View.VISIBLE);
                binding.layoutSpeakingEvaluating.setVisibility(View.GONE);
            }

            @Override
            public void onElapsedTimeChanged(long elapsedMs) {
                if (isFinishing() || isDestroyed()) {
                    return;
                }
                binding.tvRecordingTimer.setText(
                        PersonalizedExerciseFormatter.formatRecordingTimer(elapsedMs)
                );
            }

            @Override
            public void onRecordingCompleted(
                    @NonNull File wavFile,
                    double durationSec,
                    boolean reachedMaxLimit
            ) {
                if (isFinishing() || isDestroyed()) {
                    WavAudioRecorder.unmarkFileInUse(wavFile);
                    WavAudioHelper.deleteQuietly(wavFile);
                    return;
                }
                binding.tvRecordingTimer.setVisibility(View.GONE);
                if (durationSec < MIN_RECORDING_DURATION_SEC) {
                    WavAudioRecorder.unmarkFileInUse(wavFile);
                    WavAudioHelper.deleteQuietly(wavFile);
                    binding.btnRecordSpeaking.setEnabled(true);
                    binding.btnRecordSpeaking.setText(R.string.exercises_btn_record_answer);
                    showSpeakingError(getString(R.string.exercises_recording_too_short));
                    return;
                }
                submitRecordedSpeakingDrill(wavFile);
            }

            @Override
            public void onRecordingCancelled() {
                if (isFinishing() || isDestroyed()) {
                    return;
                }
                binding.tvRecordingTimer.setVisibility(View.GONE);
                binding.btnRecordSpeaking.setEnabled(true);
                binding.btnRecordSpeaking.setText(R.string.exercises_btn_record_answer);
            }

            @Override
            public void onRecordingError(@NonNull String errorMessage) {
                if (isFinishing() || isDestroyed()) {
                    return;
                }
                binding.tvRecordingTimer.setVisibility(View.GONE);
                binding.btnRecordSpeaking.setEnabled(true);
                binding.btnRecordSpeaking.setText(R.string.exercises_btn_record_answer);
                showSpeakingError(errorMessage);
            }
        });

        if (!started) {
            showSpeakingError("Unable to start microphone recording.");
        }
    }

    private void submitRecordedSpeakingDrill(@NonNull File wavFile) {
        if (currentPlan == null || currentIndex >= currentPlan.getExercises().size()) {
            WavAudioRecorder.unmarkFileInUse(wavFile);
            WavAudioHelper.deleteQuietly(wavFile);
            return;
        }
        cleanupActiveTempFile();
        activeTempWavFile = wavFile;
        WavAudioRecorder.markFileInUse(wavFile);

        isEvaluatingSpeaking = true;
        binding.btnRecordSpeaking.setEnabled(false);
        binding.btnRecordSpeaking.setText(R.string.exercises_btn_record_answer);
        binding.layoutSpeakingEvaluating.setVisibility(View.VISIBLE);
        binding.tvSpeakingError.setVisibility(View.GONE);

        PersonalizedExerciseDto exercise = currentPlan.getExercises().get(currentIndex);
        evalHandle = repository.evaluateSpeakingDrill(wavFile, exercise, result -> runOnUiThread(() -> {
            WavAudioRecorder.unmarkFileInUse(wavFile);
            WavAudioHelper.deleteQuietly(wavFile);
            if (activeTempWavFile == wavFile) {
                activeTempWavFile = null;
            }
            if (isFinishing() || isDestroyed()) {
                return;
            }
            isEvaluatingSpeaking = false;
            binding.layoutSpeakingEvaluating.setVisibility(View.GONE);
            binding.btnRecordSpeaking.setEnabled(true);
            binding.btnRecordSpeaking.setText(R.string.exercises_btn_record_answer);

            if (result.isSuccess() && result.getData() != null) {
                renderSpeakingResult(result.getData());
            } else {
                String msg = result.getMessage() != null
                        ? result.getMessage()
                        : getString(R.string.exercises_error_default);
                showSpeakingError(msg);
            }
        }));
    }

    private void renderSpeakingResult(@NonNull SpeakingDrillEvaluationResponseDto eval) {
        boolean passed = eval.isPassed();
        if (passed) {
            currentSpeakingPassed = true;
        }

        binding.cardSpeakingResult.setVisibility(View.VISIBLE);
        binding.tvSpeakingResultHeader.setText(
                PersonalizedExerciseFormatter.formatSpeakingResultHeader(passed, eval.getScore())
        );
        binding.tvSpeakingResultHeader.setTextColor(
                ContextCompat.getColor(this, passed ? R.color.sw_primary : R.color.sw_secondary)
        );
        binding.tvSpeakingTranscript.setText(
                !eval.getTranscript().isEmpty() ? eval.getTranscript() : "—"
        );

        String targetsSummary = PersonalizedExerciseFormatter.formatTargetsSummary(
                eval.getTargetsHit(),
                eval.getTargetsMissed()
        );
        if (targetsSummary != null) {
            binding.tvSpeakingTargetsStatus.setText(targetsSummary);
            binding.tvSpeakingTargetsStatus.setVisibility(View.VISIBLE);
        } else {
            binding.tvSpeakingTargetsStatus.setVisibility(View.GONE);
        }
        binding.tvSpeakingFeedback.setText(eval.getFeedback());

        if (currentPlan != null) {
            boolean isLast = (currentIndex == currentPlan.getExercises().size() - 1);
            if (passed) {
                binding.btnNextExercise.setText(
                        isLast ? R.string.exercises_btn_finish : R.string.exercises_btn_next
                );
            }
        }
    }

    private void showSpeakingError(@NonNull String message) {
        binding.tvSpeakingError.setText(message);
        binding.tvSpeakingError.setVisibility(View.VISIBLE);
    }

    private void onMcqOptionSelected(int selectedIdx) {
        if (currentPlan == null || currentMcqAnswered) {
            return;
        }
        List<PersonalizedExerciseDto> exercises = currentPlan.getExercises();
        if (currentIndex >= exercises.size()) {
            return;
        }
        PersonalizedExerciseDto exercise = exercises.get(currentIndex);
        Integer correctIdx = exercise.getCorrectOptionIndex();
        boolean isCorrect = (correctIdx != null && correctIdx == selectedIdx);

        currentMcqAnswered = true;
        mcqTotalCount += 1;
        if (isCorrect) {
            mcqCorrectCount += 1;
        }

        MaterialButton[] optionButtons = getOptionButtons();
        for (int i = 0; i < optionButtons.length; i++) {
            optionButtons[i].setEnabled(false);
            if (correctIdx != null && i == correctIdx) {
                optionButtons[i].setTextColor(ContextCompat.getColor(this, R.color.sw_primary));
            } else if (i == selectedIdx && !isCorrect) {
                optionButtons[i].setTextColor(ContextCompat.getColor(this, R.color.sw_secondary));
            }
        }

        binding.cardExerciseFeedback.setVisibility(View.VISIBLE);
        binding.tvExerciseFeedbackTitle.setText(
                isCorrect ? R.string.exercises_feedback_correct : R.string.exercises_feedback_incorrect
        );
        binding.tvExerciseFeedbackTitle.setTextColor(
                ContextCompat.getColor(this, isCorrect ? R.color.sw_primary : R.color.sw_secondary)
        );
        binding.tvExerciseFeedbackBody.setText(
                exercise.getExplanation() != null ? exercise.getExplanation() : ""
        );
        binding.btnNextExercise.setEnabled(true);
    }

    private void advanceExercise() {
        if (currentPlan != null && currentIndex < currentPlan.getExercises().size()) {
            PersonalizedExerciseDto current = currentPlan.getExercises().get(currentIndex);
            boolean isSpeaking = !PersonalizedExerciseFormatter.TYPE_MULTIPLE_CHOICE.equalsIgnoreCase(
                    current.getExerciseType() != null ? current.getExerciseType().trim() : ""
            );
            if (isSpeaking) {
                speakingTotalCount += 1;
                if (currentSpeakingPassed) {
                    speakingPassedCount += 1;
                }
            }
        }
        currentIndex += 1;
        renderCurrentExercise();
    }

    private void showCompletedState() {
        if (currentPlan == null) {
            return;
        }
        stopRecorderAndCleanupTempFile();
        binding.cardExercisesLoading.setVisibility(View.GONE);
        binding.cardExercisesError.setVisibility(View.GONE);
        binding.layoutActivePractice.setVisibility(View.GONE);
        binding.cardExercisesCompleted.setVisibility(View.VISIBLE);

        int total = currentPlan.getExercises().size();
        binding.tvExercisesCompletedSummary.setText(
                PersonalizedExerciseFormatter.formatCompletionSummaryWithSpeaking(
                        total,
                        mcqTotalCount,
                        mcqCorrectCount,
                        speakingTotalCount,
                        speakingPassedCount
                )
        );
        binding.tvExercisesCompletedFocus.setText(
                PersonalizedExerciseFormatter.formatFocusHeader(
                        currentPlan.getPrimaryFocusDimension(),
                        currentPlan.getSecondaryFocusDimension()
                )
        );
    }

    private void stopRecorderAndCleanupTempFile() {
        if (audioRecorder != null && audioRecorder.isRecording()) {
            audioRecorder.cancelRecording();
        }
        cleanupActiveTempFile();
    }

    private void cleanupActiveTempFile() {
        if (activeTempWavFile != null) {
            WavAudioRecorder.unmarkFileInUse(activeTempWavFile);
            WavAudioHelper.deleteQuietly(activeTempWavFile);
            activeTempWavFile = null;
        }
    }

    @NonNull
    private MaterialButton[] getOptionButtons() {
        return new MaterialButton[]{
                binding.btnOption0,
                binding.btnOption1,
                binding.btnOption2,
                binding.btnOption3
        };
    }

    private void redirectToLogin() {
        Intent intent = new Intent(this, LoginActivity.class);
        intent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK | Intent.FLAG_ACTIVITY_CLEAR_TASK);
        startActivity(intent);
        finish();
    }
}
