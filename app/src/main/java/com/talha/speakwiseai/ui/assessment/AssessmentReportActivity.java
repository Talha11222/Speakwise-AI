package com.talha.speakwiseai.ui.assessment;

import android.content.Context;
import android.content.Intent;
import android.os.Bundle;
import android.view.View;
import android.widget.LinearLayout;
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

import com.google.firebase.auth.FirebaseAuth;
import com.talha.speakwiseai.R;
import com.talha.speakwiseai.data.remote.api.dto.AssessmentReportResponseDto;
import com.talha.speakwiseai.data.remote.api.dto.DimensionResultDto;
import com.talha.speakwiseai.databinding.ActivityAssessmentReportBinding;
import com.talha.speakwiseai.ui.auth.LoginActivity;

/**
 * Displays the speaking assessment status and completed Fluency, Grammar, and Pronunciation
 * report for a single completed conversation session.
 *
 * Delegates all state management and bounded lifecycle-aware polling to
 * {@link AssessmentReportViewModel}. Never displays fabricated overall scores,
 * CEFR/IELTS labels, or unvalidated learning tiers.
 */
public class AssessmentReportActivity extends AppCompatActivity {

    public static final String EXTRA_SESSION_ID = "extra_assessment_session_id";
    public static final String EXTRA_TOPIC_TITLE = "extra_assessment_topic_title";

    private ActivityAssessmentReportBinding binding;
    private AssessmentReportViewModel viewModel;
    @Nullable
    private String sessionId;
    @Nullable
    private String topicTitle;

    @NonNull
    public static Intent createIntent(
            @NonNull Context context,
            @NonNull String sessionId,
            @Nullable String topicTitle
    ) {
        Intent intent = new Intent(context, AssessmentReportActivity.class);
        intent.putExtra(EXTRA_SESSION_ID, sessionId.trim());
        if (topicTitle != null && !topicTitle.trim().isEmpty()) {
            intent.putExtra(EXTRA_TOPIC_TITLE, topicTitle.trim());
        }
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
        topicTitle = getIntent() != null ? getIntent().getStringExtra(EXTRA_TOPIC_TITLE) : null;
        if (sessionId == null || sessionId.trim().isEmpty()) {
            finish();
            return;
        }

        EdgeToEdge.enable(this);
        binding = ActivityAssessmentReportBinding.inflate(getLayoutInflater());
        setContentView(binding.getRoot());

        ViewCompat.setOnApplyWindowInsetsListener(binding.assessmentReportRoot, (v, insets) -> {
            Insets systemBars = insets.getInsets(WindowInsetsCompat.Type.systemBars());
            v.setPadding(systemBars.left, systemBars.top, systemBars.right, systemBars.bottom);
            return insets;
        });

        viewModel = new ViewModelProvider(this).get(AssessmentReportViewModel.class);
        setupListeners();
        observeViewModel();
        viewModel.bindSession(sessionId);
    }

    @Override
    protected void onStart() {
        super.onStart();
        if (FirebaseAuth.getInstance().getCurrentUser() == null) {
            redirectToLogin();
            return;
        }
        if (viewModel != null) {
            viewModel.onScreenActive();
        }
    }

    @Override
    protected void onStop() {
        if (viewModel != null) {
            viewModel.onScreenInactive();
        }
        super.onStop();
    }

    private void setupListeners() {
        binding.btnBackAssessment.setOnClickListener(v -> finish());
        binding.btnErrorBack.setOnClickListener(v -> finish());

        binding.btnRefreshAssessmentHeader.setOnClickListener(v -> {
            if (viewModel != null) {
                viewModel.refreshStatus();
            }
        });

        binding.btnRefreshStatus.setOnClickListener(v -> {
            if (viewModel != null) {
                viewModel.refreshStatus();
            }
        });

        binding.btnGenerateAssessment.setOnClickListener(v -> {
            if (viewModel != null) {
                viewModel.triggerAssessment();
            }
        });

        binding.btnErrorRetry.setOnClickListener(v -> {
            if (viewModel == null) {
                return;
            }
            AssessmentReportViewModel.UiState state = viewModel.getCurrentState();
            if (state.getState() == AssessmentReportViewModel.State.FAILED && state.isCanRetry()) {
                viewModel.triggerAssessment();
            } else if (state.isCanRetry()) {
                viewModel.refreshStatus();
            }
        });
    }

    private void observeViewModel() {
        viewModel.getUiState().observe(this, this::renderUiState);
    }

    private void renderUiState(@Nullable AssessmentReportViewModel.UiState uiState) {
        if (uiState == null || binding == null) {
            return;
        }

        boolean busy = uiState.getState() == AssessmentReportViewModel.State.LOADING
                || uiState.isTriggerInFlight();
        binding.btnRefreshAssessmentHeader.setEnabled(!busy);
        binding.btnGenerateAssessment.setEnabled(!busy);
        binding.btnRefreshStatus.setEnabled(!busy);
        binding.btnErrorRetry.setEnabled(!busy);

        binding.cardNotAssessed.setVisibility(View.GONE);
        binding.cardInProgress.setVisibility(View.GONE);
        binding.layoutCompletedReport.setVisibility(View.GONE);
        binding.cardErrorState.setVisibility(View.GONE);

        switch (uiState.getState()) {
            case IDLE:
                if (uiState.isCanGenerate()) {
                    binding.cardNotAssessed.setVisibility(View.VISIBLE);
                } else {
                    binding.cardInProgress.setVisibility(View.VISIBLE);
                    binding.tvProgressStageTitle.setText(
                            AssessmentReportFormatter.formatProgressStage(null)
                    );
                }
                break;

            case LOADING:
            case PENDING:
            case PROCESSING:
                binding.cardInProgress.setVisibility(View.VISIBLE);
                binding.tvProgressStageTitle.setText(
                        AssessmentReportFormatter.formatProgressStage(uiState.getProgressStage())
                );
                binding.tvProgressSubtitle.setText(
                        uiState.isPollingExhausted()
                                ? R.string.assessment_polling_paused_subtitle
                                : R.string.assessment_in_progress_subtitle
                );
                break;

            case COMPLETED:
                binding.layoutCompletedReport.setVisibility(View.VISIBLE);
                bindCompletedReport(uiState.getReport());
                break;

            case FAILED:
                binding.cardErrorState.setVisibility(View.VISIBLE);
                binding.tvErrorTitle.setText(R.string.assessment_failed_title);
                binding.tvErrorMessage.setText(
                        uiState.getErrorMessage() != null
                                ? uiState.getErrorMessage()
                                : getString(R.string.assessment_failed_title)
                );
                binding.btnErrorRetry.setText(R.string.assessment_btn_retry);
                binding.btnErrorRetry.setVisibility(
                        uiState.isCanRetry() ? View.VISIBLE : View.GONE
                );
                break;

            case ERROR:
            default:
                binding.cardErrorState.setVisibility(View.VISIBLE);
                binding.tvErrorTitle.setText(R.string.assessment_error_title);
                binding.tvErrorMessage.setText(
                        uiState.getErrorMessage() != null
                                ? uiState.getErrorMessage()
                                : getString(R.string.assessment_error_title)
                );
                binding.btnErrorRetry.setText(R.string.btn_retry);
                binding.btnErrorRetry.setVisibility(
                        uiState.isCanRetry() ? View.VISIBLE : View.GONE
                );
                break;
        }
    }

    private void bindCompletedReport(@Nullable AssessmentReportResponseDto report) {
        String displayTitle = (topicTitle != null && !topicTitle.isEmpty())
                ? topicTitle
                : (sessionId != null ? sessionId : "");
        binding.tvReportSessionTitle.setText(displayTitle);

        int turnCount = report != null ? report.getEvaluatedTurnCount() : 0;
        binding.tvReportTurnCount.setText(
                getString(R.string.assessment_turns_evaluated_format, turnCount)
        );

        DimensionResultDto fluency = report != null ? report.getDimension("fluency") : null;
        DimensionResultDto grammar = report != null ? report.getDimension("grammar") : null;
        DimensionResultDto pronunciation = report != null ? report.getDimension("pronunciation") : null;

        bindDimensionCard(
                fluency,
                binding.tvFluencyStatusPill,
                binding.tvFluencyScore,
                binding.tvFluencyConfidence,
                binding.tvFluencyEvidence,
                binding.layoutFluencyStrengths,
                binding.tvFluencyStrengthsBody,
                binding.layoutFluencyImprovements,
                binding.tvFluencyImprovementsBody
        );

        bindDimensionCard(
                grammar,
                binding.tvGrammarStatusPill,
                binding.tvGrammarScore,
                binding.tvGrammarConfidence,
                binding.tvGrammarEvidence,
                binding.layoutGrammarStrengths,
                binding.tvGrammarStrengthsBody,
                binding.layoutGrammarImprovements,
                binding.tvGrammarImprovementsBody
        );

        bindDimensionCard(
                pronunciation,
                binding.tvPronunciationStatusPill,
                binding.tvPronunciationScore,
                binding.tvPronunciationConfidence,
                binding.tvPronunciationEvidence,
                binding.layoutPronunciationStrengths,
                binding.tvPronunciationStrengthsBody,
                binding.layoutPronunciationImprovements,
                binding.tvPronunciationImprovementsBody
        );
    }

    private void bindDimensionCard(
            @Nullable DimensionResultDto dim,
            @NonNull TextView statusPill,
            @NonNull TextView scoreView,
            @NonNull TextView confidenceView,
            @NonNull TextView evidenceView,
            @NonNull LinearLayout strengthsLayout,
            @NonNull TextView strengthsBody,
            @NonNull LinearLayout improvementsLayout,
            @NonNull TextView improvementsBody
    ) {
        String normalizedStatus = AssessmentReportFormatter.normalizeDimensionStatus(dim);
        statusPill.setText(AssessmentReportFormatter.formatDimensionStatusLabel(dim));
        scoreView.setText(AssessmentReportFormatter.formatDimensionScore(dim));

        if (AssessmentReportFormatter.STATUS_UNAVAILABLE.equals(normalizedStatus)) {
            scoreView.setTextColor(ContextCompat.getColor(this, R.color.sw_text_muted));
            statusPill.setTextColor(ContextCompat.getColor(this, R.color.sw_text_secondary));
        } else if (AssessmentReportFormatter.STATUS_LOW_CONFIDENCE.equals(normalizedStatus)) {
            scoreView.setTextColor(ContextCompat.getColor(this, R.color.sw_secondary));
            statusPill.setTextColor(ContextCompat.getColor(this, R.color.sw_accent_lavender_text));
        } else {
            scoreView.setTextColor(ContextCompat.getColor(this, R.color.sw_primary));
            statusPill.setTextColor(ContextCompat.getColor(this, R.color.sw_on_primary_container));
        }

        String confidenceText = AssessmentReportFormatter.formatConfidenceLabel(dim);
        if (confidenceText != null) {
            confidenceView.setText(confidenceText);
            confidenceView.setVisibility(View.VISIBLE);
        } else {
            confidenceView.setVisibility(View.GONE);
        }

        String evidence = (dim != null && dim.getEvidenceSummary() != null
                && !dim.getEvidenceSummary().trim().isEmpty())
                ? dim.getEvidenceSummary().trim()
                : getString(R.string.assessment_unavailable_default);
        evidenceView.setText(evidence);

        String strengths = dim != null
                ? AssessmentReportFormatter.formatBulletList(dim.getStrengths())
                : null;
        if (strengths != null) {
            strengthsBody.setText(strengths);
            strengthsLayout.setVisibility(View.VISIBLE);
        } else {
            strengthsLayout.setVisibility(View.GONE);
        }

        String improvements = dim != null
                ? AssessmentReportFormatter.formatBulletList(dim.getAreasToImprove())
                : null;
        if (improvements != null) {
            improvementsBody.setText(improvements);
            improvementsLayout.setVisibility(View.VISIBLE);
        } else {
            improvementsLayout.setVisibility(View.GONE);
        }
    }

    private void redirectToLogin() {
        Intent intent = new Intent(this, LoginActivity.class);
        intent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK | Intent.FLAG_ACTIVITY_CLEAR_TASK);
        startActivity(intent);
        finish();
    }
}
