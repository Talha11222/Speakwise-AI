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
    public void testEvaluatingProgressStageIncludesAllFiveDimensions() {
        assertEquals(
                "Evaluating fluency, grammar, pronunciation, vocabulary, and coherence",
                AssessmentReportFormatter.formatProgressStage("EVALUATING")
        );
    }

    @Test
    public void testOverallScorecardAndTierFormatting() {
        assertEquals("78.0 / 100", AssessmentReportFormatter.formatOverallScore(78.0));
        assertEquals("Not available", AssessmentReportFormatter.formatOverallScore(null));
        assertEquals("Not available", AssessmentReportFormatter.formatOverallScore(Double.NaN));

        assertEquals("Foundation", AssessmentReportFormatter.formatLearningTier("FOUNDATION"));
        assertEquals("Developing", AssessmentReportFormatter.formatLearningTier("DEVELOPING"));
        assertEquals("Competent", AssessmentReportFormatter.formatLearningTier("COMPETENT"));
        assertEquals("Advanced", AssessmentReportFormatter.formatLearningTier("ADVANCED"));
        assertNull(AssessmentReportFormatter.formatLearningTier(null));
        assertNull(AssessmentReportFormatter.formatLearningTier("UNKNOWN"));

        assertEquals("Confidence: 80%", AssessmentReportFormatter.formatOverallConfidence(0.80));
        assertNull(AssessmentReportFormatter.formatOverallConfidence(null));
    }

    @Test
    public void testFiveDimensionDtoSupportsVocabularyAndCoherence() {
        String json = "{"
                + "\"assessment_id\":\"assess_0005\","
                + "\"session_id\":\"sess_0005\","
                + "\"status\":\"COMPLETED\","
                + "\"schema_version\":\"1.0\","
                + "\"rubric_version\":\"rubric-v1.0\","
                + "\"pipeline_version\":\"assessment-v0.1\","
                + "\"evaluated_turn_count\":3,"
                + "\"overall_score\":81.4,"
                + "\"overall_confidence\":0.82,"
                + "\"learning_tier_recommendation\":\"COMPETENT\","
                + "\"strengths\":[\"Fluency (88.0/100): Steady pace.\"],"
                + "\"areas_to_improve\":[\"Grammar (72.0/100): Watch verb tense.\"],"
                + "\"dimension_results\":{"
                + "  \"vocabulary\":{\"score\":79.5,\"confidence\":0.75,\"status\":\"SCORED\"},"
                + "  \"coherence\":{\"score\":80.0,\"confidence\":0.78,\"status\":\"SCORED\"}"
                + "},"
                + "\"requested_at\":1000,\"started_at\":1001,\"completed_at\":1005,\"updated_at\":1005"
                + "}";
        AssessmentReportResponseDto report = gson.fromJson(json, AssessmentReportResponseDto.class);
        assertEquals(Double.valueOf(81.4), report.getOverallScore());
        assertEquals(Double.valueOf(0.82), report.getOverallConfidence());
        assertEquals("COMPETENT", report.getLearningTierRecommendation());
        assertEquals(1, report.getStrengths().size());
        assertEquals(1, report.getAreasToImprove().size());
        assertEquals("79.5 / 100", AssessmentReportFormatter.formatDimensionScore(report.getDimension("vocabulary")));
        assertEquals("80.0 / 100", AssessmentReportFormatter.formatDimensionScore(report.getDimension("coherence")));
    }
}
