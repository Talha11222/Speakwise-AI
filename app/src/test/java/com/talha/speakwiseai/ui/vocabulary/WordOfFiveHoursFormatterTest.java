package com.talha.speakwiseai.ui.vocabulary;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

import com.google.gson.Gson;
import com.talha.speakwiseai.data.remote.api.dto.LearntWordDto;
import com.talha.speakwiseai.data.remote.api.dto.WordOfFiveHoursResponseDto;

import org.junit.Test;

public class WordOfFiveHoursFormatterTest {

    private final Gson gson = new Gson();

    @Test
    public void testCountdownFormatting() {
        assertEquals("Next in 4h 58m", WordOfFiveHoursFormatter.formatCountdown(4 * 3600 + 58 * 60));
        assertEquals("Next in 45m", WordOfFiveHoursFormatter.formatCountdown(45 * 60));
        assertEquals("Next in 1m", WordOfFiveHoursFormatter.formatCountdown(10));
        assertEquals("New word ready", WordOfFiveHoursFormatter.formatCountdown(0));
        assertEquals("New word ready", WordOfFiveHoursFormatter.formatCountdown(-5));
    }

    @Test
    public void testMetaAndButtonLabelFormatting() {
        assertEquals(
                "/ɪnˈevɪtəbəl/ • adjective",
                WordOfFiveHoursFormatter.formatMeta("/ɪnˈevɪtəbəl/", "adjective")
        );
        assertEquals(
                "adjective",
                WordOfFiveHoursFormatter.formatMeta(null, "adjective")
        );
        assertEquals(
                "adjective",
                WordOfFiveHoursFormatter.formatMeta("   ", "adjective")
        );
        assertEquals(
                "Learnt Words (0)",
                WordOfFiveHoursFormatter.formatLearntButtonLabel(0)
        );
        assertEquals(
                "Learnt Words (12)",
                WordOfFiveHoursFormatter.formatLearntButtonLabel(12)
        );
    }

    @Test
    public void testGsonDeserializesWordOfFiveHoursResponse() {
        String json = "{"
                + "\"slot_id\":\"slot_100000\","
                + "\"word\":\"inevitable\","
                + "\"phonetic\":\"/ɪnˈevɪtəbəl/\","
                + "\"part_of_speech\":\"adjective\","
                + "\"definition\":\"Certain to happen; unavoidable.\","
                + "\"example\":\"Some nervous hesitation is inevitable.\","
                + "\"window_hours\":5,"
                + "\"next_word_at\":1800018000,"
                + "\"seconds_until_next\":17800,"
                + "\"acknowledged\":true,"
                + "\"source\":\"curated_fallback\","
                + "\"learnt_words_count\":1,"
                + "\"learnt_words\":[{"
                + "  \"word\":\"inevitable\","
                + "  \"phonetic\":\"/ɪnˈevɪtəbəl/\","
                + "  \"part_of_speech\":\"adjective\","
                + "  \"definition\":\"Certain to happen; unavoidable.\","
                + "  \"example\":\"Some nervous hesitation is inevitable.\","
                + "  \"learned_at\":1800000200"
                + "}]"
                + "}";
        WordOfFiveHoursResponseDto dto =
                gson.fromJson(json, WordOfFiveHoursResponseDto.class);
        assertEquals("slot_100000", dto.getSlotId());
        assertEquals("inevitable", dto.getWord());
        assertEquals("/ɪnˈevɪtəbəl/", dto.getPhonetic());
        assertEquals("adjective", dto.getPartOfSpeech());
        assertTrue(dto.isAcknowledged());
        assertEquals(1, dto.getLearntWordsCount());
        assertEquals(1, dto.getLearntWords().size());
        LearntWordDto item = dto.getLearntWords().get(0);
        assertEquals("inevitable", item.getWord());
        assertEquals(1800000200L, item.getLearnedAt());

        String unackJson = json.replace("\"acknowledged\":true", "\"acknowledged\":false");
        WordOfFiveHoursResponseDto unack =
                gson.fromJson(unackJson, WordOfFiveHoursResponseDto.class);
        assertFalse(unack.isAcknowledged());
    }
}
