package com.talha.speakwiseai;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertTrue;

import com.talha.speakwiseai.data.model.ConversationSession;
import com.talha.speakwiseai.data.model.LearningTier;
import com.talha.speakwiseai.data.repository.SessionHistoryRepository;
import com.talha.speakwiseai.ui.history.SessionHistoryAdapter;
import com.talha.speakwiseai.ui.history.SessionHistoryViewModel;

import org.junit.Test;

import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/**
 * Stage 2B.5.2 unit tests for Firestore-to-ConversationSession mapping, missing optional fields,
 * ACTIVE/COMPLETED status handling, timestamp formatting, cursor pagination, duplicate prevention,
 * refresh reset, and empty/error UI states.
 */
public class SessionHistoryTest {

    @Test
    public void mapDocumentMap_mapsAllBackendFirestoreFieldsForActiveAndCompleted() {
        Map<String, Object> activeMap = new HashMap<>();
        activeMap.put("sessionId", "sess_active_1");
        activeMap.put("uid", "uid_owner");
        activeMap.put("topicId", "daily_routines");
        activeMap.put("topicTitle", "Daily Routines & Habits");
        activeMap.put("topicCategory", "Everyday Life");
        activeMap.put("topicDescription", "Morning habits");
        activeMap.put("learningTier", "DEVELOPING");
        activeMap.put("status", "ACTIVE");
        activeMap.put("turnCount", 2L);
        activeMap.put("openingPrompt", "How do you start your day?");
        activeMap.put("lastMessagePreview", "That sounds relaxing!");
        activeMap.put("startedAt", 1765000000000L);
        activeMap.put("updatedAt", 1765000120000L);
        activeMap.put("endedAt", 0L);

        ConversationSession active = SessionHistoryRepository.mapDocumentMap("doc_1", activeMap);
        assertNotNull(active);
        assertEquals("sess_active_1", active.getSessionId());
        assertEquals("daily_routines", active.getTopicId());
        assertEquals("Daily Routines & Habits", active.getTopicTitle());
        assertEquals("Everyday Life", active.getTopicCategory());
        assertEquals(LearningTier.DEVELOPING, active.getLearningTier());
        assertTrue(active.isActive());
        assertEquals("ACTIVE", active.getStatus());
        assertEquals(2, active.getTurnCount());
        assertEquals("That sounds relaxing!", active.getLastMessagePreview());
        assertEquals(1765000000000L, active.getStartedAt());
        assertEquals(1765000120000L, active.getUpdatedAt());
        assertEquals(0L, active.getEndedAt());

        Map<String, Object> completedMap = new HashMap<>(activeMap);
        completedMap.put("sessionId", "sess_done_2");
        completedMap.put("status", "COMPLETED");
        completedMap.put("endedAt", 1765000500000L);

        ConversationSession completed = SessionHistoryRepository.mapDocumentMap("doc_2", completedMap);
        assertNotNull(completed);
        assertFalse(completed.isActive());
        assertEquals("COMPLETED", completed.getStatus());
        assertEquals(1765000500000L, completed.getEndedAt());
    }

    @Test
    public void mapDocumentMap_handlesMissingOptionalFieldsAndNullSafely() {
        Map<String, Object> minimal = new HashMap<>();
        minimal.put("openingPrompt", "Tell me about your favorite dish.");
        minimal.put("startedAt", 1765000000000L);

        ConversationSession mapped = SessionHistoryRepository.mapDocumentMap("fallback_doc_id", minimal);
        assertNotNull(mapped);
        assertEquals("fallback_doc_id", mapped.getSessionId());
        assertEquals("Speaking Practice", mapped.getTopicTitle());
        assertEquals("General", mapped.getTopicCategory());
        assertEquals(LearningTier.FOUNDATION, mapped.getLearningTier());
        assertTrue(mapped.isActive());
        assertEquals(0, mapped.getTurnCount());
        assertEquals("Tell me about your favorite dish.", mapped.getLastMessagePreview());
        assertEquals(1765000000000L, mapped.getUpdatedAt());

        assertNull(SessionHistoryRepository.mapDocumentMap("doc", null));
        assertNull(SessionHistoryRepository.mapDocumentMap("", Collections.emptyMap()));
    }

    @Test
    public void timestampHelpers_selectBestTimestampAndFormatCleanly() {
        ConversationSession completed = new ConversationSession(
                "s1", "t1", "Food", "Life", LearningTier.DEVELOPING, "COMPLETED",
                3, "preview", 1765000000000L, 1765000100000L, 1765000200000L
        );
        ConversationSession active = new ConversationSession(
                "s2", "t1", "Food", "Life", LearningTier.DEVELOPING, "ACTIVE",
                1, "preview", 1765000000000L, 1765000150000L, 0L
        );
        ConversationSession fallbackStarted = new ConversationSession(
                "s3", "t1", "Food", "Life", LearningTier.DEVELOPING, "ACTIVE",
                0, "preview", 1765000000000L, 0L, 0L
        );

        assertEquals(1765000200000L, SessionHistoryAdapter.selectDisplayTimestamp(completed));
        assertEquals(1765000150000L, SessionHistoryAdapter.selectDisplayTimestamp(active));
        assertEquals(1765000000000L, SessionHistoryAdapter.selectDisplayTimestamp(fallbackStarted));

        String formatted = SessionHistoryAdapter.formatTimestamp(1765000200000L, Locale.US);
        assertFalse(formatted.isEmpty());
        assertEquals("", SessionHistoryAdapter.formatTimestamp(0L, Locale.US));
    }

    @Test
    public void paginationState_tracksCursorPreventsRapidDuplicatesAndDeduplicatesItems() {
        SessionHistoryViewModel.PaginationState state = new SessionHistoryViewModel.PaginationState();

        // Initial load
        assertTrue(state.beginInitialLoad());
        assertFalse("Duplicate initial load while in flight must be blocked", state.beginInitialLoad());
        assertFalse("Load more while in flight must be blocked", state.beginLoadMore());

        ConversationSession s1 = sampleSession("s1", "ACTIVE");
        ConversationSession s2 = sampleSession("s2", "COMPLETED");
        state.onPageLoaded(Arrays.asList(s1, s2), "cursor_page_1", true, true);

        assertEquals(SessionHistoryViewModel.UiMode.CONTENT, state.getUiMode());
        assertEquals(2, state.getItems().size());
        assertTrue(state.hasMore());
        assertEquals("cursor_page_1", state.getCursorToken());

        // Rapid Load More guard
        assertTrue(state.beginLoadMore());
        assertFalse("Second rapid Load More must be blocked", state.beginLoadMore());
        assertFalse("Refresh while Load More in flight must be blocked", state.beginRefresh());

        // Page 2 includes s2 again (shifted updatedAt) + new s3 -> deduplicated cleanly!
        ConversationSession s3 = sampleSession("s3", "COMPLETED");
        state.onPageLoaded(Arrays.asList(s2, s3), "cursor_page_2", false, false);

        assertEquals(3, state.getItems().size());
        assertEquals("s1", state.getItems().get(0).getSessionId());
        assertEquals("s2", state.getItems().get(1).getSessionId());
        assertEquals("s3", state.getItems().get(2).getSessionId());
        assertFalse(state.hasMore());
        assertFalse("Load More when hasMore=false must be blocked", state.beginLoadMore());
    }

    @Test
    public void paginationState_refreshResetsCursorAndReplacesList() {
        SessionHistoryViewModel.PaginationState state = new SessionHistoryViewModel.PaginationState();
        assertTrue(state.beginInitialLoad());
        state.onPageLoaded(
                Arrays.asList(sampleSession("old_1", "ACTIVE"), sampleSession("old_2", "COMPLETED")),
                "cursor_old",
                true,
                true
        );
        assertEquals("cursor_old", state.getCursorToken());

        assertTrue(state.beginRefresh());
        assertNull("Refresh must reset cursor token", state.getCursorToken());

        state.onPageLoaded(
                Collections.singletonList(sampleSession("fresh_1", "ACTIVE")),
                "cursor_fresh",
                false,
                true
        );
        assertEquals(1, state.getItems().size());
        assertEquals("fresh_1", state.getItems().get(0).getSessionId());
        assertEquals("cursor_fresh", state.getCursorToken());
        assertFalse(state.hasMore());
    }

    @Test
    public void paginationState_handlesEmptyAndErrorStatesCorrectly() {
        // Empty state on initial load
        SessionHistoryViewModel.PaginationState emptyState = new SessionHistoryViewModel.PaginationState();
        assertTrue(emptyState.beginInitialLoad());
        emptyState.onPageLoaded(Collections.emptyList(), null, false, true);
        assertEquals(SessionHistoryViewModel.UiMode.EMPTY, emptyState.getUiMode());
        assertTrue(emptyState.getItems().isEmpty());
        assertFalse(emptyState.hasMore());

        // Error state when list is empty
        SessionHistoryViewModel.PaginationState errorState = new SessionHistoryViewModel.PaginationState();
        assertTrue(errorState.beginInitialLoad());
        errorState.onPageFailed("Permission denied");
        assertEquals(SessionHistoryViewModel.UiMode.ERROR, errorState.getUiMode());
        assertEquals("Permission denied", errorState.getErrorMessage());

        // Error during Load More preserves existing CONTENT list
        SessionHistoryViewModel.PaginationState contentErr = new SessionHistoryViewModel.PaginationState();
        assertTrue(contentErr.beginInitialLoad());
        contentErr.onPageLoaded(
                Collections.singletonList(sampleSession("s1", "ACTIVE")),
                "cursor_1",
                true,
                true
        );
        assertTrue(contentErr.beginLoadMore());
        contentErr.onPageFailed("Network unavailable");
        assertEquals(SessionHistoryViewModel.UiMode.CONTENT, contentErr.getUiMode());
        assertEquals(1, contentErr.getItems().size());
        assertEquals("Network unavailable", contentErr.getErrorMessage());
    }

    private static ConversationSession sampleSession(String id, String status) {
        return new ConversationSession(
                id, "daily_routines", "Daily Routines", "Everyday Life",
                LearningTier.DEVELOPING, status, 1, "Preview",
                1765000000000L, 1765000100000L, "COMPLETED".equals(status) ? 1765000200000L : 0L
        );
    }
}
