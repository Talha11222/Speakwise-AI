package com.talha.speakwiseai;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertTrue;

import com.google.gson.Gson;
import com.talha.speakwiseai.data.model.ConversationSession;
import com.talha.speakwiseai.data.model.LearningTier;
import com.talha.speakwiseai.data.remote.api.dto.DimensionResultDto;
import com.talha.speakwiseai.ui.assessment.AssessmentReportFormatter;
import com.talha.speakwiseai.ui.assessment.AssessmentReportViewModel.State;
import com.talha.speakwiseai.ui.assessment.AssessmentReportViewModel.UiState;

import org.junit.Test;

import java.util.Arrays;
import java.util.Collections;

/**
 * Mission 3.5.4 JVM unit tests covering completed-session-only navigation gating,
 * null/unavailable score protection, SCORED / LOW_CONFIDENCE / UNAVAILABLE formatting,
 * empty bullet hiding, progress stage labels, and retry visibility rules.
 */
public class AssessmentReportPresentationTest {

    private final Gson gson = new Gson();

    private ConversationSession makeSession(String sessionId, String status) {
        return new ConversationSession(
                sessionId,
                "daily_routine",
                "Daily Routine",
                "Everyday Life",
                LearningTier.DEVELOPING,
                status,
                3,
                "Preview",
                1765000000000L,
                1765000100000L,
                "COMPLETED".equals(status) ? 1765000100000L : 0L
        );
    }

    @Test
    public void testCanLaunchAssessmentOnlyForCompletedSessionsWithValidId() {
        assertTrue(AssessmentReportFormatter.canLaunchAssessment(
                makeSession("sess_done_1", "COMPLETED")
        ));
        assertFalse(AssessmentReportFormatter.canLaunchAssessment(
                makeSession("sess_active_1", "ACTIVE")
        ));
        assertFalse(AssessmentReportFormatter.canLaunchAssessment(
                makeSession("   ", "COMPLETED")
        ));
        assertFalse(AssessmentReportFormatter.canLaunchAssessment(null));
    }

    @Test
    public void testProgressStageFormattingCoversAllBackendStages() {
        assertEquals("Queued for assessment", AssessmentReportFormatter.formatProgressStage("QUEUED"));
        assertEquals("Loading conversation turns", AssessmentReportFormatter.formatProgressStage("LOADING_SESSION"));
        assertEquals("Evaluating fluency, grammar, pronunciation, vocabulary, and coherence", AssessmentReportFormatter.formatProgressStage("EVALUATING"));
        assertEquals("Finalizing assessment report", AssessmentReportFormatter.formatProgressStage("AGGREGATING"));
        assertEquals("Assessment complete", AssessmentReportFormatter.formatProgressStage("DONE"));
        assertEquals("Assessment failed", AssessmentReportFormatter.formatProgressStage("FAILED"));
        assertEquals("Preparing assessment", AssessmentReportFormatter.formatProgressStage(null));
    }

    @Test
    public void testDimensionFormattingDistinguishesScoredLowConfidenceAndUnavailableWithoutZeroFallback() {
        DimensionResultDto scored = gson.fromJson(
                "{\"score\":84.5,\"confidence\":0.91,\"status\":\"SCORED\","
                        + "\"evidence_summary\":\"3 usable turns.\","
                        + "\"strengths\":[\"Clear pace\"],\"areas_to_improve\":[]}",
                DimensionResultDto.class
        );
        assertEquals("SCORED", AssessmentReportFormatter.normalizeDimensionStatus(scored));
        assertEquals("Scored", AssessmentReportFormatter.formatDimensionStatusLabel(scored));
        assertEquals("84.5 / 100", AssessmentReportFormatter.formatDimensionScore(scored));
        assertEquals("High confidence (91%)", AssessmentReportFormatter.formatConfidenceLabel(scored));

        DimensionResultDto lowConf = gson.fromJson(
                "{\"score\":68.0,\"confidence\":0.48,\"status\":\"LOW_CONFIDENCE\","
                        + "\"evidence_summary\":\"1 usable turn.\"}",
                DimensionResultDto.class
        );
        assertEquals("LOW_CONFIDENCE", AssessmentReportFormatter.normalizeDimensionStatus(lowConf));
        assertEquals("Low Confidence", AssessmentReportFormatter.formatDimensionStatusLabel(lowConf));
        assertEquals("68.0 / 100", AssessmentReportFormatter.formatDimensionScore(lowConf));
        assertEquals("Low confidence (48%)", AssessmentReportFormatter.formatConfidenceLabel(lowConf));

        // UNAVAILABLE with null score MUST NEVER display 0 or 0.0
        DimensionResultDto unavailable = gson.fromJson(
                "{\"score\":null,\"confidence\":null,\"status\":\"UNAVAILABLE\","
                        + "\"evidence_summary\":\"Grammar provider disabled.\"}",
                DimensionResultDto.class
        );
        assertEquals("UNAVAILABLE", AssessmentReportFormatter.normalizeDimensionStatus(unavailable));
        assertEquals("Unavailable", AssessmentReportFormatter.formatDimensionStatusLabel(unavailable));
        assertEquals("Unavailable", AssessmentReportFormatter.formatDimensionScore(unavailable));
        assertNull(AssessmentReportFormatter.formatConfidenceLabel(unavailable));

        // Even malformed SCORED with null score degrades safely to Unavailable (never 0.0)
        DimensionResultDto malformedScoredNull = gson.fromJson(
                "{\"score\":null,\"confidence\":0.8,\"status\":\"SCORED\"}",
                DimensionResultDto.class
        );
        assertEquals("UNAVAILABLE", AssessmentReportFormatter.normalizeDimensionStatus(malformedScoredNull));
        assertEquals("Unavailable", AssessmentReportFormatter.formatDimensionScore(malformedScoredNull));
        assertNull(AssessmentReportFormatter.formatConfidenceLabel(malformedScoredNull));
    }

    @Test
    public void testBulletListHidesEmptyListsAndFormatsNonEmptyItems() {
        assertNull(AssessmentReportFormatter.formatBulletList(null));
        assertNull(AssessmentReportFormatter.formatBulletList(Collections.emptyList()));
        assertNull(AssessmentReportFormatter.formatBulletList(Arrays.asList("   ", "")));

        String formatted = AssessmentReportFormatter.formatBulletList(
                Arrays.asList("Steady pace", "  ", "Minimal hesitation")
        );
        assertNotNull(formatted);
        assertEquals("• Steady pace\n• Minimal hesitation", formatted);
    }

    @Test
    public void testRetryVisibilityRulesAcrossFailedAndErrorUiStates() {
        UiState retryableFail = new UiState(
                State.FAILED, "sess_1", "FAILED", 1, null,
                "Failed once", "RUNNER_ERROR", 200,
                false, true, false, false
        );
        assertTrue(retryableFail.isCanRetry());

        UiState maxAttemptsFail = new UiState(
                State.FAILED, "sess_1", "FAILED", 3, null,
                "Max attempts reached", "MAX_ATTEMPTS_EXCEEDED", 409,
                false, false, false, false
        );
        assertFalse(maxAttemptsFail.isCanRetry());

        UiState authError = new UiState(
                State.ERROR, "sess_1", null, 0, null,
                "Forbidden", null, 403,
                false, false, false, false
        );
        assertFalse(authError.isCanRetry());
    }
}
