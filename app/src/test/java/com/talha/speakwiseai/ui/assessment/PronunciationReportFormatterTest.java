package com.talha.speakwiseai.ui.assessment;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertNull;

import com.google.gson.Gson;
import com.talha.speakwiseai.data.remote.api.dto.AssessmentReportResponseDto;
import com.talha.speakwiseai.data.remote.api.dto.DimensionResultDto;

import org.junit.Test;

/**
 * JVM unit tests for displaying the "pronunciation" dimension on the Assessment Report screen.
 */
public class PronunciationReportFormatterTest {

    private final Gson gson = new Gson();

    @Test
    public void testPronunciationScoredFormattingAndBullets() {
        String json = "{"
                + "\"assessment_id\":\"assess_0001\","
                + "\"session_id\":\"sess_0001\","
                + "\"status\":\"COMPLETED\","
                + "\"schema_version\":\"1.0\","
                + "\"rubric_version\":\"rubric-v1.0\","
                + "\"pipeline_version\":\"assessment-v0.1\","
                + "\"evaluated_turn_count\":3,"
                + "\"dimension_results\":{"
                + "  \"pronunciation\":{"
                + "    \"score\":86.0,"
                + "    \"confidence\":0.85,"
                + "    \"status\":\"SCORED\","
                + "    \"evidence_summary\":\"Evaluated 120 phonemes across 3/3 committed turns.\","
                + "    \"strengths\":[\"Clear vowel articulation\"],"
                + "    \"areas_to_improve\":[\"Focus on final consonant clusters\"],"
                + "    \"evaluator_version\":\"pronunciation-v0.1\""
                + "  }"
                + "},"
                + "\"requested_at\":1000,\"started_at\":1001,\"completed_at\":1005,\"updated_at\":1005"
                + "}";
        AssessmentReportResponseDto report = gson.fromJson(json, AssessmentReportResponseDto.class);
        DimensionResultDto pron = report.getDimension("pronunciation");
        assertNotNull(pron);

        assertEquals("SCORED", AssessmentReportFormatter.normalizeDimensionStatus(pron));
        assertEquals("Scored", AssessmentReportFormatter.formatDimensionStatusLabel(pron));
        assertEquals("86.0 / 100", AssessmentReportFormatter.formatDimensionScore(pron));
        assertEquals("High confidence (85%)", AssessmentReportFormatter.formatConfidenceLabel(pron));
        assertEquals("• Clear vowel articulation", AssessmentReportFormatter.formatBulletList(pron.getStrengths()));
        assertEquals(
                "• Focus on final consonant clusters",
                AssessmentReportFormatter.formatBulletList(pron.getAreasToImprove())
        );
    }

    @Test
    public void testPronunciationLowConfidenceFormatting() {
        DimensionResultDto lowConf = gson.fromJson(
                "{\"score\":72.5,\"confidence\":0.55,\"status\":\"LOW_CONFIDENCE\","
                        + "\"evidence_summary\":\"Evaluated 20 phonemes across 1/1 committed turn.\"}",
                DimensionResultDto.class
        );
        assertEquals("LOW_CONFIDENCE", AssessmentReportFormatter.normalizeDimensionStatus(lowConf));
        assertEquals("Low Confidence", AssessmentReportFormatter.formatDimensionStatusLabel(lowConf));
        assertEquals("72.5 / 100", AssessmentReportFormatter.formatDimensionScore(lowConf));
        assertEquals("Moderate confidence (55%)", AssessmentReportFormatter.formatConfidenceLabel(lowConf));
    }

    @Test
    public void testPronunciationUnavailableAndMissingNeverFallbackToZero() {
        DimensionResultDto unavailable = gson.fromJson(
                "{\"score\":null,\"confidence\":null,\"status\":\"UNAVAILABLE\","
                        + "\"evidence_summary\":\"Pronunciation evaluation unavailable.\","
                        + "\"strengths\":[],\"areas_to_improve\":[]}",
                DimensionResultDto.class
        );
        assertEquals("UNAVAILABLE", AssessmentReportFormatter.normalizeDimensionStatus(unavailable));
        assertEquals("Unavailable", AssessmentReportFormatter.formatDimensionStatusLabel(unavailable));
        assertEquals("Unavailable", AssessmentReportFormatter.formatDimensionScore(unavailable));
        assertNull(AssessmentReportFormatter.formatConfidenceLabel(unavailable));
        assertNull(AssessmentReportFormatter.formatBulletList(unavailable.getStrengths()));
        assertNull(AssessmentReportFormatter.formatBulletList(unavailable.getAreasToImprove()));

        // Missing pronunciation key (null DTO)
        assertEquals("UNAVAILABLE", AssessmentReportFormatter.normalizeDimensionStatus(null));
        assertEquals("Unavailable", AssessmentReportFormatter.formatDimensionScore(null));
        assertNull(AssessmentReportFormatter.formatConfidenceLabel(null));
    }

    @Test
    public void testEvaluatingProgressStageIncludesPronunciation() {
        assertEquals(
                "Evaluating fluency, grammar, and pronunciation",
                AssessmentReportFormatter.formatProgressStage("EVALUATING")
        );
    }
}
