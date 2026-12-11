package com.talha.speakwiseai.ui.conversation;

import android.Manifest;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.provider.Settings;
import android.view.View;
import android.widget.Toast;

import androidx.activity.EdgeToEdge;
import androidx.activity.result.ActivityResultLauncher;
import androidx.activity.result.contract.ActivityResultContracts;
import androidx.annotation.NonNull;
import androidx.annotation.Nullable;
import androidx.appcompat.app.AlertDialog;
import androidx.appcompat.app.AppCompatActivity;
import androidx.core.app.ActivityCompat;
import androidx.core.content.ContextCompat;
import androidx.core.graphics.Insets;
import androidx.core.view.ViewCompat;
import androidx.core.view.WindowInsetsCompat;
import androidx.lifecycle.ViewModelProvider;
import androidx.recyclerview.widget.LinearLayoutManager;

import com.google.android.material.dialog.MaterialAlertDialogBuilder;
import com.talha.speakwiseai.R;
import com.talha.speakwiseai.data.audio.SpeakWiseTtsManager;
import com.talha.speakwiseai.data.audio.WavAudioRecorder;
import com.talha.speakwiseai.data.local.PendingTurnStore;
import com.talha.speakwiseai.data.model.ConversationMessage;
import com.talha.speakwiseai.data.model.ConversationSession;
import com.talha.speakwiseai.data.model.LoadedSessionResult;
import com.talha.speakwiseai.data.model.StartedSessionResult;
import com.talha.speakwiseai.databinding.ActivityConversationBinding;
import com.talha.speakwiseai.ui.assessment.AssessmentReportActivity;
import com.talha.speakwiseai.ui.assessment.AssessmentReportFormatter;
import com.talha.speakwiseai.ui.auth.LoginActivity;

import java.io.File;
import java.io.Serializable;
import java.util.Locale;

/**
 * Conversation screen coordinating WAV recording, Groq Whisper STT upload,
 * idempotent Gemini turn submission (`/api/v1/conversation/turn`),
 * process-death PendingTurn recovery, and native Android TextToSpeech playback.
 */
public class ConversationActivity extends AppCompatActivity {

    public static final String EXTRA_STARTED_SESSION = "extra_started_session";
    public static final String EXTRA_EXISTING_SESSION = "extra_existing_session";

    private ActivityConversationBinding binding;
    private ConversationViewModel viewModel;
    private ConversationMessageAdapter messageAdapter;
    private WavAudioRecorder audioRecorder;
    private SpeakWiseTtsManager ttsManager;

    private final Handler uiHandler = new Handler(Looper.getMainLooper());
    @Nullable
    private Runnable cooldownUnlockRunnable;
    @Nullable
    private AlertDialog endSessionDialog;

    private final ActivityResultLauncher<String> recordAudioPermissionLauncher =
            registerForActivityResult(
                    new ActivityResultContracts.RequestPermission(),
                    isGranted -> {
                        if (isGranted) {
                            startAudioRecording();
                        } else {
                            boolean canAskAgain = ActivityCompat.shouldShowRequestPermissionRationale(
                                    this,
                                    Manifest.permission.RECORD_AUDIO
                            );
                            if (canAskAgain) {
                                viewModel.onPermissionDenied(
                                        getString(R.string.mic_permission_denied_message),
                                        false
                                );
                            } else {
                                viewModel.onPermissionDenied(
                                        getString(R.string.mic_permission_permanently_denied_message),
                                        true
                                );
                            }
                        }
                    }
            );

    private final WavAudioRecorder.RecordingListener recordingListener =
            new WavAudioRecorder.RecordingListener() {
                @Override
                public void onRecordingStarted() {
                    viewModel.onRecordingStarted();
                }

                @Override
                public void onElapsedTimeChanged(long elapsedMs) {
                    viewModel.onElapsedTimeChanged(elapsedMs);
                }

                @Override
                public void onRecordingCompleted(
                        @NonNull File wavFile,
                        double durationSec,
                        boolean reachedMaxLimit
                ) {
                    if (reachedMaxLimit) {
                        Toast.makeText(
                                ConversationActivity.this,
                                R.string.conversation_max_duration_reached_notice,
                                Toast.LENGTH_SHORT
                        ).show();
                    }
                    viewModel.uploadRecordedAudio(wavFile);
                }

                @Override
                public void onRecordingCancelled() {
                    viewModel.onRecordingCancelled();
                }

                @Override
                public void onRecordingError(@NonNull String errorMessage) {
                    viewModel.onRecordingFailed(errorMessage);
                }
            };

    private final SpeakWiseTtsManager.TtsListener ttsListener =
            new SpeakWiseTtsManager.TtsListener() {
                @Override
                public void onSpeakingStateChanged(
                        boolean isSpeaking,
                        @Nullable String activeMessageId
                ) {
                    if (binding == null) {
                        return;
                    }
                    binding.barTtsSpeaking.setVisibility(isSpeaking ? View.VISIBLE : View.GONE);
                    if (messageAdapter != null) {
                        messageAdapter.setSpeakingMessageId(isSpeaking ? activeMessageId : null);
                    }
                }

                @Override
                public void onTtsUnavailable(@NonNull String reasonMessage) {
                    if (!isFinishing() && !isDestroyed()) {
                        Toast.makeText(
                                ConversationActivity.this,
                                reasonMessage,
                                Toast.LENGTH_SHORT
                        ).show();
                    }
                }
            };

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);

        viewModel = new ViewModelProvider(this).get(ConversationViewModel.class);
        if (!viewModel.isUserSignedIn()) {
            redirectToLogin();
            return;
        }
        viewModel.attachPendingTurnStore(new PendingTurnStore.SharedPrefsStore(this));

        StartedSessionResult started = readStartedSession(getIntent());
        LoadedSessionResult existing = readExistingSession(getIntent());
        if (started == null && existing == null && !viewModel.isInitialized()) {
            // Never render an empty conversation screen.
            finish();
            return;
        }
        if (started != null) {
            viewModel.initializeFromStartedSession(
                    started,
                    getString(R.string.pending_turn_recovered_message)
            );
        } else if (existing != null) {
            viewModel.initializeFromExistingSession(
                    existing,
                    getString(R.string.pending_turn_recovered_message),
                    getString(R.string.turn_in_flight_409_message)
            );
        }

        EdgeToEdge.enable(this);
        binding = ActivityConversationBinding.inflate(getLayoutInflater());
        setContentView(binding.getRoot());

        ViewCompat.setOnApplyWindowInsetsListener(binding.conversationRoot, (v, insets) -> {
            Insets systemBars = insets.getInsets(WindowInsetsCompat.Type.systemBars());
            v.setPadding(systemBars.left, systemBars.top, systemBars.right, systemBars.bottom);
            return insets;
        });

        audioRecorder = new WavAudioRecorder(getCacheDir());
        ttsManager = new SpeakWiseTtsManager(this, ttsListener);

        messageAdapter = new ConversationMessageAdapter(this::handleAiBubbleSpeakClicked);
        LinearLayoutManager layoutManager = new LinearLayoutManager(this);
        layoutManager.setStackFromEnd(true);
        binding.rvConversationMessages.setLayoutManager(layoutManager);
        binding.rvConversationMessages.setAdapter(messageAdapter);

        setupListeners();
        observeViewModel();
    }

    @Override
    protected void onStart() {
        // Mark TTS active BEFORE super.onStart() so LiveData opening-question event can speak.
        if (ttsManager != null) {
            ttsManager.onActivityStarted();
        }
        super.onStart();
        if (viewModel != null && !viewModel.isUserSignedIn()) {
            redirectToLogin();
        }
    }

    @Override
    protected void onStop() {
        super.onStop();
        cancelCooldownTimer();
        // Immediately stop TTS and discard queued speech so async init can never speak in background
        if (ttsManager != null) {
            ttsManager.onActivityStopped();
        }
        if (audioRecorder != null && audioRecorder.isRecording()) {
            audioRecorder.cancelRecording();
            if (viewModel != null) {
                viewModel.onRecordingCancelled();
            }
        }
    }

    @Override
    protected void onDestroy() {
        cancelCooldownTimer();
        if (endSessionDialog != null) {
            endSessionDialog.dismiss();
            endSessionDialog = null;
        }
        if (ttsManager != null) {
            ttsManager.shutdown();
            ttsManager = null;
        }
        if (audioRecorder != null) {
            audioRecorder.release();
            audioRecorder = null;
        }
        super.onDestroy();
    }

    private void setupListeners() {
        binding.btnBackConversation.setOnClickListener(v -> finish());
        binding.btnEndSession.setOnClickListener(v -> handleEndSessionTap());
        binding.btnViewAssessment.setOnClickListener(v -> handleViewAssessmentTap());

        binding.btnStopTtsSpeaking.setOnClickListener(v -> {
            if (ttsManager != null) {
                ttsManager.stop();
            }
        });

        binding.frameMicDockPreview.setOnClickListener(v -> handleMicrophoneTap());

        binding.btnCancelRecording.setOnClickListener(v -> {
            if (audioRecorder != null) {
                audioRecorder.cancelRecording();
            }
        });

        binding.btnDoneSendRecording.setOnClickListener(v -> {
            if (audioRecorder != null && audioRecorder.isRecording()) {
                binding.btnDoneSendRecording.setEnabled(false);
                binding.btnCancelRecording.setEnabled(false);
                audioRecorder.stopAndFinalize();
            }
        });

        binding.btnDismissDockError.setOnClickListener(v -> {
            cancelCooldownTimer();
            viewModel.dismissErrorAndCleanup();
        });

        binding.btnDockErrorAction.setOnClickListener(v -> {
            ConversationViewModel.DockError err = viewModel.getDockErrorState().getValue();
            if (err == null) {
                return;
            }
            switch (err.getAction()) {
                case OPEN_SETTINGS:
                    openAppSettings();
                    break;
                case RETRY_UPLOAD:
                    viewModel.retryPendingUpload();
                    break;
                case RETRY_TURN:
                case CHECK_IN_FLIGHT_TURN:
                    viewModel.retryPendingTurn();
                    break;
                case RETRY_END_SESSION:
                    if (ttsManager != null) {
                        ttsManager.stop();
                    }
                    viewModel.requestEndSession();
                    break;
                case NONE:
                default:
                    break;
            }
        });
    }

    private void handleViewAssessmentTap() {
        ConversationSession session = viewModel != null
                ? viewModel.getSessionState().getValue()
                : null;
        if (!AssessmentReportFormatter.canLaunchAssessment(session) || session == null) {
            return;
        }
        if (ttsManager != null) {
            ttsManager.stop();
        }
        startActivity(AssessmentReportActivity.createIntent(
                this,
                session.getSessionId(),
                session.getTopicTitle()
        ));
    }

    private void handleEndSessionTap() {
        if (viewModel.isSessionCompleted()
                || viewModel.isBusy()
                || (audioRecorder != null && audioRecorder.isRecording())) {
            return;
        }
        // If an unfinished pending turn exists, let ViewModel surface the protection banner
        // instead of asking to end the session.
        if (viewModel.hasPendingTurn()) {
            viewModel.requestEndSession();
            return;
        }
        if (endSessionDialog != null && endSessionDialog.isShowing()) {
            return;
        }
        endSessionDialog = new MaterialAlertDialogBuilder(this)
                .setTitle(R.string.dialog_end_session_title)
                .setMessage(R.string.dialog_end_session_message)
                .setNegativeButton(R.string.btn_cancel_recording, null)
                .setPositiveButton(R.string.dialog_end_session_confirm, (dialog, which) -> {
                    if (audioRecorder != null && audioRecorder.isRecording()) {
                        return;
                    }
                    if (ttsManager != null) {
                        ttsManager.stop();
                    }
                    viewModel.requestEndSession();
                })
                .show();
    }

    private void handleAiBubbleSpeakClicked(@NonNull ConversationMessage message) {
        if (ttsManager == null) {
            return;
        }
        String currentlySpeakingId = ttsManager.getActiveMessageId();
        if (currentlySpeakingId != null && currentlySpeakingId.equals(message.getMessageId())) {
            ttsManager.stop();
        } else {
            ttsManager.speak(message.getMessageId(), message.getText());
        }
    }

    private void handleMicrophoneTap() {
        if (!viewModel.canStartRecording()
                || (audioRecorder != null && audioRecorder.isRecording())) {
            return;
        }
        // Always silence TTS before starting AudioRecord so AI voice is not recorded
        if (ttsManager != null) {
            ttsManager.stop();
        }
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO)
                == PackageManager.PERMISSION_GRANTED) {
            startAudioRecording();
        } else {
            recordAudioPermissionLauncher.launch(Manifest.permission.RECORD_AUDIO);
        }
    }

    private void startAudioRecording() {
        if (audioRecorder == null || viewModel.isBusy()) {
            return;
        }
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO)
                != PackageManager.PERMISSION_GRANTED) {
            return;
        }
        audioRecorder.startRecording(recordingListener);
    }

    private void observeViewModel() {
        viewModel.getSessionState().observe(this, this::bindSessionHeader);

        viewModel.getMessagesState().observe(this, messages -> {
            if (messages == null) {
                return;
            }
            messageAdapter.submitMessages(messages);
            if (!messages.isEmpty()) {
                binding.rvConversationMessages.scrollToPosition(messages.size() - 1);
            }
        });

        viewModel.getDockModeState().observe(this, this::renderDockMode);

        viewModel.getElapsedRecordingMsState().observe(this, elapsedMs -> {
            long safeMs = elapsedMs != null ? elapsedMs : 0L;
            binding.tvRecordingTimer.setText(getString(
                    R.string.conversation_dock_timer_format,
                    formatElapsedMmSs(safeMs)
            ));
        });

        viewModel.getDockErrorState().observe(this, this::renderDockError);

        viewModel.getTtsSpeechEvent().observe(this, event -> {
            if (event == null) {
                return;
            }
            viewModel.consumeTtsSpeechEvent();
            if (ttsManager != null) {
                ttsManager.speak(event.getMessageId(), event.getText());
            }
        });
    }

    private void renderDockMode(@Nullable ConversationViewModel.DockMode mode) {
        if (mode == null) {
            mode = ConversationViewModel.DockMode.IDLE;
        }
        switch (mode) {
            case RECORDING:
                binding.layoutDockIdleRow.setVisibility(View.GONE);
                binding.layoutDockCompletedRow.setVisibility(View.GONE);
                binding.layoutDockRecordingRow.setVisibility(View.VISIBLE);
                binding.btnCancelRecording.setEnabled(true);
                binding.btnDoneSendRecording.setEnabled(true);
                binding.btnEndSession.setEnabled(false);
                break;

            case UPLOADING:
                binding.layoutDockRecordingRow.setVisibility(View.GONE);
                binding.layoutDockCompletedRow.setVisibility(View.GONE);
                binding.layoutDockIdleRow.setVisibility(View.VISIBLE);
                binding.progressDockUploading.setVisibility(View.VISIBLE);
                binding.frameMicDockPreview.setVisibility(View.GONE);
                binding.tvDockStatusTitle.setText(R.string.conversation_dock_uploading_title);
                binding.tvDockStatusSubtitle.setText(R.string.conversation_dock_uploading_subtitle);
                binding.btnEndSession.setEnabled(false);
                break;

            case WAITING_FOR_AI:
                binding.layoutDockRecordingRow.setVisibility(View.GONE);
                binding.layoutDockCompletedRow.setVisibility(View.GONE);
                binding.layoutDockIdleRow.setVisibility(View.VISIBLE);
                binding.progressDockUploading.setVisibility(View.VISIBLE);
                binding.frameMicDockPreview.setVisibility(View.GONE);
                binding.tvDockStatusTitle.setText(R.string.conversation_dock_thinking_title);
                binding.tvDockStatusSubtitle.setText(R.string.conversation_dock_thinking_subtitle);
                binding.btnEndSession.setEnabled(false);
                break;

            case ENDING_SESSION:
                binding.layoutDockRecordingRow.setVisibility(View.GONE);
                binding.layoutDockCompletedRow.setVisibility(View.GONE);
                binding.layoutDockIdleRow.setVisibility(View.VISIBLE);
                binding.progressDockUploading.setVisibility(View.VISIBLE);
                binding.frameMicDockPreview.setVisibility(View.GONE);
                binding.tvDockStatusTitle.setText(R.string.conversation_dock_ending_title);
                binding.tvDockStatusSubtitle.setText(R.string.conversation_dock_ending_subtitle);
                binding.btnEndSession.setEnabled(false);
                break;

            case COMPLETED:
                binding.layoutDockRecordingRow.setVisibility(View.GONE);
                binding.layoutDockIdleRow.setVisibility(View.GONE);
                binding.layoutDockCompletedRow.setVisibility(View.VISIBLE);
                binding.btnEndSession.setVisibility(View.GONE);
                break;

            case IDLE:
            default:
                binding.layoutDockRecordingRow.setVisibility(View.GONE);
                binding.layoutDockCompletedRow.setVisibility(View.GONE);
                binding.layoutDockIdleRow.setVisibility(View.VISIBLE);
                binding.progressDockUploading.setVisibility(View.GONE);
                binding.frameMicDockPreview.setVisibility(View.VISIBLE);
                binding.frameMicDockPreview.setEnabled(true);
                binding.frameMicDockPreview.setAlpha(1.0f);
                binding.tvDockStatusTitle.setText(R.string.conversation_dock_ready_title);
                binding.tvDockStatusSubtitle.setText(R.string.conversation_dock_ready_subtitle);
                boolean active = !viewModel.isSessionCompleted();
                binding.btnEndSession.setVisibility(active ? View.VISIBLE : View.GONE);
                binding.btnEndSession.setEnabled(active);
                break;
        }
    }

    private void renderDockError(@Nullable ConversationViewModel.DockError error) {
        cancelCooldownTimer();
        if (error == null) {
            binding.cardDockError.setVisibility(View.GONE);
            return;
        }
        binding.cardDockError.setVisibility(View.VISIBLE);
        binding.tvDockErrorMessage.setText(error.getMessage());

        switch (error.getAction()) {
            case OPEN_SETTINGS:
                binding.btnDockErrorAction.setVisibility(View.VISIBLE);
                binding.btnDockErrorAction.setEnabled(true);
                binding.btnDockErrorAction.setText(R.string.btn_open_settings);
                break;

            case RETRY_UPLOAD:
                binding.btnDockErrorAction.setVisibility(View.VISIBLE);
                binding.btnDockErrorAction.setEnabled(true);
                binding.btnDockErrorAction.setText(R.string.btn_retry_upload);
                break;

            case RETRY_TURN:
                binding.btnDockErrorAction.setVisibility(View.VISIBLE);
                binding.btnDockErrorAction.setEnabled(true);
                binding.btnDockErrorAction.setText(R.string.btn_retry_ai_reply);
                break;

            case CHECK_IN_FLIGHT_TURN:
                binding.btnDockErrorAction.setVisibility(View.VISIBLE);
                if (error.getCooldownMs() > 0L) {
                    binding.btnDockErrorAction.setEnabled(false);
                    binding.btnDockErrorAction.setText(R.string.btn_wait_moment);
                    cooldownUnlockRunnable = () -> {
                        if (binding != null) {
                            binding.btnDockErrorAction.setEnabled(true);
                            binding.btnDockErrorAction.setText(R.string.btn_check_reply);
                        }
                    };
                    uiHandler.postDelayed(cooldownUnlockRunnable, error.getCooldownMs());
                } else {
                    binding.btnDockErrorAction.setEnabled(true);
                    binding.btnDockErrorAction.setText(R.string.btn_check_reply);
                }
                break;

            case RETRY_END_SESSION:
                binding.btnDockErrorAction.setVisibility(View.VISIBLE);
                binding.btnDockErrorAction.setEnabled(true);
                binding.btnDockErrorAction.setText(R.string.btn_retry_end_session);
                break;

            case NONE:
            default:
                binding.btnDockErrorAction.setVisibility(View.GONE);
                break;
        }
    }

    private void cancelCooldownTimer() {
        if (cooldownUnlockRunnable != null) {
            uiHandler.removeCallbacks(cooldownUnlockRunnable);
            cooldownUnlockRunnable = null;
        }
    }

    private void bindSessionHeader(@Nullable ConversationSession session) {
        if (session == null) {
            return;
        }
        binding.tvSessionCategoryPill.setText(session.getTopicCategory());
        binding.tvSessionTopicTitle.setText(session.getTopicTitle());
        binding.tvSessionTierBadge.setText(getString(
                R.string.conversation_tier_badge_format,
                session.getLearningTier().getDisplayName()
        ));
        binding.tvSessionTurnPill.setText(session.getTurnCount() == 0
                ? getString(R.string.conversation_turn_count_zero)
                : getString(R.string.conversation_turn_count_format, session.getTurnCount()));
        binding.tvSessionStatusLabel.setText(session.isActive()
                ? R.string.conversation_active_badge
                : R.string.conversation_completed_badge);
        binding.btnEndSession.setVisibility(session.isActive() ? View.VISIBLE : View.GONE);
    }

    private void openAppSettings() {
        Intent intent = new Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS);
        intent.setData(Uri.fromParts("package", getPackageName(), null));
        startActivity(intent);
    }

    @NonNull
    private static String formatElapsedMmSs(long elapsedMs) {
        long totalSeconds = Math.max(0L, elapsedMs / 1000L);
        long minutes = totalSeconds / 60L;
        long seconds = totalSeconds % 60L;
        return String.format(Locale.US, "%02d:%02d", minutes, seconds);
    }

    @Nullable
    @SuppressWarnings("deprecation")
    private static StartedSessionResult readStartedSession(@Nullable Intent intent) {
        if (intent == null) {
            return null;
        }
        Serializable extra;
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            extra = intent.getSerializableExtra(EXTRA_STARTED_SESSION, StartedSessionResult.class);
        } else {
            extra = intent.getSerializableExtra(EXTRA_STARTED_SESSION);
        }
        return extra instanceof StartedSessionResult ? (StartedSessionResult) extra : null;
    }

    @Nullable
    @SuppressWarnings("deprecation")
    private static LoadedSessionResult readExistingSession(@Nullable Intent intent) {
        if (intent == null) {
            return null;
        }
        Serializable extra;
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            extra = intent.getSerializableExtra(EXTRA_EXISTING_SESSION, LoadedSessionResult.class);
        } else {
            extra = intent.getSerializableExtra(EXTRA_EXISTING_SESSION);
        }
        return extra instanceof LoadedSessionResult ? (LoadedSessionResult) extra : null;
    }

    private void redirectToLogin() {
        Intent intent = new Intent(this, LoginActivity.class);
        intent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK | Intent.FLAG_ACTIVITY_CLEAR_TASK);
        startActivity(intent);
        finish();
    }

    @NonNull
    public static Intent createIntent(@NonNull android.content.Context context,
                                      @NonNull StartedSessionResult result) {
        return new Intent(context, ConversationActivity.class)
                .putExtra(EXTRA_STARTED_SESSION, result);
    }

    @NonNull
    public static Intent createExistingSessionIntent(@NonNull android.content.Context context,
                                                     @NonNull LoadedSessionResult result) {
        return new Intent(context, ConversationActivity.class)
                .putExtra(EXTRA_EXISTING_SESSION, result);
    }
}
