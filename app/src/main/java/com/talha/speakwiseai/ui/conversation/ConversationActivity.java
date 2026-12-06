package com.talha.speakwiseai.ui.conversation;

import android.Manifest;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.provider.Settings;
import android.view.View;
import android.widget.Toast;

import androidx.activity.EdgeToEdge;
import androidx.activity.result.ActivityResultLauncher;
import androidx.activity.result.contract.ActivityResultContracts;
import androidx.annotation.NonNull;
import androidx.annotation.Nullable;
import androidx.appcompat.app.AppCompatActivity;
import androidx.core.app.ActivityCompat;
import androidx.core.content.ContextCompat;
import androidx.core.graphics.Insets;
import androidx.core.view.ViewCompat;
import androidx.core.view.WindowInsetsCompat;
import androidx.lifecycle.ViewModelProvider;
import androidx.recyclerview.widget.LinearLayoutManager;

import com.talha.speakwiseai.R;
import com.talha.speakwiseai.data.audio.WavAudioRecorder;
import com.talha.speakwiseai.data.model.ConversationSession;
import com.talha.speakwiseai.data.model.StartedSessionResult;
import com.talha.speakwiseai.databinding.ActivityConversationBinding;
import com.talha.speakwiseai.ui.auth.LoginActivity;

import java.io.File;
import java.io.Serializable;
import java.util.Locale;

/**
 * Conversation screen opened only after the backend has created a session (201 Created).
 * Stage 2B.3: adds 16 kHz mono 16-bit PCM WAV recording and multipart upload to
 * `POST /api/v1/stt/transcribe`. Gemini conversation turns and TTS belong to Stage 2B.4.
 */
public class ConversationActivity extends AppCompatActivity {

    public static final String EXTRA_STARTED_SESSION = "extra_started_session";

    private ActivityConversationBinding binding;
    private ConversationViewModel viewModel;
    private ConversationMessageAdapter messageAdapter;
    private WavAudioRecorder audioRecorder;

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

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);

        viewModel = new ViewModelProvider(this).get(ConversationViewModel.class);
        if (!viewModel.isUserSignedIn()) {
            redirectToLogin();
            return;
        }

        StartedSessionResult started = readStartedSession(getIntent());
        if (started == null && !viewModel.isInitialized()) {
            // Never render an empty conversation screen.
            finish();
            return;
        }
        if (started != null) {
            viewModel.initializeFromStartedSession(started);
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

        messageAdapter = new ConversationMessageAdapter();
        LinearLayoutManager layoutManager = new LinearLayoutManager(this);
        layoutManager.setStackFromEnd(true);
        binding.rvConversationMessages.setLayoutManager(layoutManager);
        binding.rvConversationMessages.setAdapter(messageAdapter);

        setupListeners();
        observeViewModel();
    }

    @Override
    protected void onStart() {
        super.onStart();
        if (viewModel != null && !viewModel.isUserSignedIn()) {
            redirectToLogin();
        }
    }

    @Override
    protected void onStop() {
        super.onStop();
        // Safely stop and discard an in-progress recording if the user backgrounds/leaves the screen
        if (audioRecorder != null && audioRecorder.isRecording()) {
            audioRecorder.cancelRecording();
            if (viewModel != null) {
                viewModel.onRecordingCancelled();
            }
        }
    }

    @Override
    protected void onDestroy() {
        if (audioRecorder != null) {
            audioRecorder.release();
            audioRecorder = null;
        }
        super.onDestroy();
    }

    private void setupListeners() {
        binding.btnBackConversation.setOnClickListener(v -> finish());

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

        binding.btnDismissDockError.setOnClickListener(v -> viewModel.dismissErrorAndCleanup());

        binding.btnDockErrorAction.setOnClickListener(v -> {
            ConversationViewModel.DockError err = viewModel.getDockErrorState().getValue();
            if (err == null) {
                return;
            }
            if (err.requiresAppSettings()) {
                openAppSettings();
            } else if (err.canRetryUpload()) {
                viewModel.retryPendingUpload();
            }
        });
    }

    private void handleMicrophoneTap() {
        if (viewModel.isBusy() || (audioRecorder != null && audioRecorder.isRecording())) {
            return;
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
        viewModel.getHasTranscribedOnceState().observe(this, hasTranscribed -> {
            ConversationViewModel.DockMode mode = viewModel.getDockModeState().getValue();
            if (mode == ConversationViewModel.DockMode.IDLE) {
                renderDockMode(ConversationViewModel.DockMode.IDLE);
            }
        });

        viewModel.getElapsedRecordingMsState().observe(this, elapsedMs -> {
            long safeMs = elapsedMs != null ? elapsedMs : 0L;
            binding.tvRecordingTimer.setText(getString(
                    R.string.conversation_dock_timer_format,
                    formatElapsedMmSs(safeMs)
            ));
        });

        viewModel.getDockErrorState().observe(this, this::renderDockError);
    }

    private void renderDockMode(@Nullable ConversationViewModel.DockMode mode) {
        if (mode == null) {
            mode = ConversationViewModel.DockMode.IDLE;
        }
        switch (mode) {
            case RECORDING:
                binding.layoutDockIdleRow.setVisibility(View.GONE);
                binding.layoutDockRecordingRow.setVisibility(View.VISIBLE);
                binding.btnCancelRecording.setEnabled(true);
                binding.btnDoneSendRecording.setEnabled(true);
                break;

            case UPLOADING:
                binding.layoutDockRecordingRow.setVisibility(View.GONE);
                binding.layoutDockIdleRow.setVisibility(View.VISIBLE);
                binding.progressDockUploading.setVisibility(View.VISIBLE);
                binding.frameMicDockPreview.setVisibility(View.GONE);
                binding.tvDockStatusTitle.setText(R.string.conversation_dock_uploading_title);
                binding.tvDockStatusSubtitle.setText(R.string.conversation_dock_uploading_subtitle);
                break;

            case IDLE:
            default:
                binding.layoutDockRecordingRow.setVisibility(View.GONE);
                binding.layoutDockIdleRow.setVisibility(View.VISIBLE);
                binding.progressDockUploading.setVisibility(View.GONE);
                binding.frameMicDockPreview.setVisibility(View.VISIBLE);
                binding.frameMicDockPreview.setEnabled(true);
                binding.frameMicDockPreview.setAlpha(1.0f);
                boolean transcribedOnce = Boolean.TRUE.equals(
                        viewModel.getHasTranscribedOnceState().getValue()
                );
                binding.tvDockStatusTitle.setText(transcribedOnce
                        ? R.string.conversation_dock_transcribed_title
                        : R.string.conversation_dock_ready_title);
                binding.tvDockStatusSubtitle.setText(transcribedOnce
                        ? R.string.conversation_dock_transcribed_subtitle
                        : R.string.conversation_dock_ready_subtitle);
                break;
        }
    }

    private void renderDockError(@Nullable ConversationViewModel.DockError error) {
        if (error == null) {
            binding.cardDockError.setVisibility(View.GONE);
            return;
        }
        binding.cardDockError.setVisibility(View.VISIBLE);
        binding.tvDockErrorMessage.setText(error.getMessage());

        if (error.requiresAppSettings()) {
            binding.btnDockErrorAction.setVisibility(View.VISIBLE);
            binding.btnDockErrorAction.setText(R.string.btn_open_settings);
        } else if (error.canRetryUpload()) {
            binding.btnDockErrorAction.setVisibility(View.VISIBLE);
            binding.btnDockErrorAction.setText(R.string.btn_retry_upload);
        } else {
            binding.btnDockErrorAction.setVisibility(View.GONE);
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
        binding.tvSessionStatusLabel.setText(R.string.conversation_active_badge);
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

    private void redirectToLogin() {
        Intent intent = new Intent(this, LoginActivity.class);
        intent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK | Intent.FLAG_ACTIVITY_CLEAR_TASK);
        startActivity(intent);
        finish();
    }

    @NonNull
    static Intent createIntent(@NonNull android.content.Context context,
                               @NonNull StartedSessionResult result) {
        return new Intent(context, ConversationActivity.class)
                .putExtra(EXTRA_STARTED_SESSION, result);
    }
}
