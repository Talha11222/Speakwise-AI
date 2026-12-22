package com.talha.speakwiseai.ui.assessment;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNull;

import com.google.gson.Gson;
import com.talha.speakwiseai.data.remote.api.dto.PersonalizedExerciseDto;
import com.talha.speakwiseai.data.remote.api.dto.PersonalizedExercisePlanResponseDto;
import com.talha.speakwiseai.data.remote.api.dto.SpeakingDrillEvaluationResponseDto;

import org.junit.Test;

import java.util.Arrays;
import java.util.Collections;

public class PersonalizedExerciseFormatterTest {

    private final Gson gson = new Gson();

    @Test
    public void testDimensionLabelFormatting() {
        assertEquals("Grammar", PersonalizedExerciseFormatter.formatDimensionLabel("grammar"));
        assertEquals("Vocabulary", PersonalizedExerciseFormatter.formatDimensionLabel("vocabulary"));
        assertEquals("Coherence", PersonalizedExerciseFormatter.formatDimensionLabel("coherence"));
        assertEquals("Pronunciation", PersonalizedExerciseFormatter.formatDimensionLabel("pronunciation"));
        assertEquals("Fluency", PersonalizedExerciseFormatter.formatDimensionLabel("fluency"));
        assertEquals("Practice", PersonalizedExerciseFormatter.formatDimensionLabel(null));
    }

    @Test
    public void testExerciseTypeLabelFormatting() {
        assertEquals(
                "Quick Check",
                PersonalizedExerciseFormatter.formatExerciseTypeLabel("MULTIPLE_CHOICE")
        );
        assertEquals(
                "Speaking Drill",
                PersonalizedExerciseFormatter.formatExerciseTypeLabel("SPEAKING_DRILL")
        );
        assertEquals(
                "Speaking Drill",
                PersonalizedExerciseFormatter.formatExerciseTypeLabel(null)
        );
    }

    @Test
    public void testProgressFocusTargetsAndCompletionFormatting() {
        assertEquals("Exercise 1 of 5", PersonalizedExerciseFormatter.formatProgressLabel(0, 5));
        assertEquals("Exercise 5 of 5", PersonalizedExerciseFormatter.formatProgressLabel(4, 5));
        assertEquals("Exercise 0 of 0", PersonalizedExerciseFormatter.formatProgressLabel(0, 0));

        assertEquals(
                "Focus: Pronunciation & Grammar",
                PersonalizedExerciseFormatter.formatFocusHeader("pronunciation", "grammar")
        );
        assertEquals(
                "Focus: Vocabulary",
                PersonalizedExerciseFormatter.formatFocusHeader("vocabulary", null)
        );

        assertEquals(
                "the  •  i'm  •  that",
                PersonalizedExerciseFormatter.formatTargetsLine(Arrays.asList("the", "i'm", "that"))
        );
        assertNull(PersonalizedExerciseFormatter.formatTargetsLine(Collections.emptyList()));

        assertEquals(
                "You completed 5 personalized drills and answered 2 of 2 quick checks correctly.",
                PersonalizedExerciseFormatter.formatCompletionSummary(5, 2, 2)
        );
        assertEquals(
                "You completed 4 personalized drills.",
                PersonalizedExerciseFormatter.formatCompletionSummary(4, 0, 0)
        );
        assertEquals(
                "You completed 5 personalized drills (2/2 quick checks correct, 2/3 speaking drills passed).",
                PersonalizedExerciseFormatter.formatCompletionSummaryWithSpeaking(5, 2, 2, 3, 2)
        );
    }

    @Test
    public void testSpeakingResultAndTimerFormatting() {
        assertEquals(
                "Passed • 100.0 / 100",
                PersonalizedExerciseFormatter.formatSpeakingResultHeader(true, 100.0)
        );
        assertEquals(
                "Try Again • 18.8 / 100",
                PersonalizedExerciseFormatter.formatSpeakingResultHeader(false, 18.8)
        );
        assertEquals(
                "Hit: because, however  |  Missed: for example",
                PersonalizedExerciseFormatter.formatTargetsSummary(
                        Arrays.asList("because", "however"),
                        Collections.singletonList("for example")
                )
        );
        assertNull(PersonalizedExerciseFormatter.formatTargetsSummary(
                Collections.emptyList(), Collections.emptyList()
        ));
        assertEquals("Recording... 0:05", PersonalizedExerciseFormatter.formatRecordingTimer(5200L));
        assertEquals("Recording... 1:05", PersonalizedExerciseFormatter.formatRecordingTimer(65000L));
    }

    @Test
    public void testGsonDeserializesSpeakingEvaluationAndMinWords() {
        PersonalizedExerciseDto defaultMinWords = gson.fromJson(
                "{\"exercise_id\":\"ex_d\",\"title\":\"Drill\"}",
                PersonalizedExerciseDto.class
        );
        assertEquals(8, defaultMinWords.getMinWords());

        PersonalizedExerciseDto customMinWords = gson.fromJson(
                "{\"exercise_id\":\"ex_c\",\"min_words\":12}",
                PersonalizedExerciseDto.class
        );
        assertEquals(12, customMinWords.getMinWords());

        String evalJson = "{"
                + "\"exercise_id\":\"ex_3\","
                + "\"target_dimension\":\"coherence\","
                + "\"transcript\":\"Remote learning helps because schedules stay flexible.\","
                + "\"word_count\":8,"
                + "\"passed\":true,"
                + "\"score\":85.5,"
                + "\"targets_hit\":[\"because\"],"
                + "\"targets_missed\":[\"however\"],"
                + "\"feedback\":\"Nice job!\""
                + "}";
        SpeakingDrillEvaluationResponseDto eval =
                gson.fromJson(evalJson, SpeakingDrillEvaluationResponseDto.class);
        assertEquals("ex_3", eval.getExerciseId());
        assertEquals("coherence", eval.getTargetDimension());
        assertEquals(8, eval.getWordCount());
        assertEquals(true, eval.isPassed());
        assertEquals(85.5, eval.getScore(), 0.001);
        assertEquals(1, eval.getTargetsHit().size());
        assertEquals(1, eval.getTargetsMissed().size());
        assertEquals("Nice job!", eval.getFeedback());
    }

    @Test
    public void testGsonDeserializesExercisePlanDto() {
        String json = "{"
                + "\"session_id\":\"sess_123\","
                + "\"overall_score\":76.2,"
                + "\"learning_tier_recommendation\":\"COMPETENT\","
                + "\"primary_focus_dimension\":\"pronunciation\","
                + "\"secondary_focus_dimension\":\"grammar\","
                + "\"plan_summary\":\"Focused on Pronunciation and Grammar.\","
                + "\"exercises\":[{"
                + "  \"exercise_id\":\"ex_1\","
                + "  \"target_dimension\":\"grammar\","
                + "  \"exercise_type\":\"MULTIPLE_CHOICE\","
                + "  \"title\":\"Article Precision\","
                + "  \"focus_reason\":\"Grammar was 68.0/100.\","
                + "  \"instruction\":\"Choose the right sentence.\","
                + "  \"prompt\":\"Which sentence is correct?\","
                + "  \"options\":[\"A\",\"B\",\"C\"],"
                + "  \"correct_option_index\":1,"
                + "  \"explanation\":\"Use 'the'.\","
                + "  \"practice_targets\":[\"the\",\"an\"]"
                + "}]"
                + "}";
        PersonalizedExercisePlanResponseDto plan =
                gson.fromJson(json, PersonalizedExercisePlanResponseDto.class);
        assertEquals("sess_123", plan.getSessionId());
        assertEquals(1, plan.getExercises().size());
        PersonalizedExerciseDto ex = plan.getExercises().get(0);
        assertEquals("Article Precision", ex.getTitle());
        assertEquals(Integer.valueOf(1), ex.getCorrectOptionIndex());
        assertEquals(3, ex.getOptions().size());
        assertEquals(2, ex.getPracticeTargets().size());
    }
}
