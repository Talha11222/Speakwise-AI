package com.talha.speakwiseai;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertTrue;

import com.talha.speakwiseai.data.model.ConversationMessage;
import com.talha.speakwiseai.data.model.ConversationSession;
import com.talha.speakwiseai.data.model.LearningTier;
import com.talha.speakwiseai.data.model.LoadedSessionResult;
import com.talha.speakwiseai.data.model.PendingTurn;
import com.talha.speakwiseai.data.repository.SessionHistoryRepository;
import com.talha.speakwiseai.data.repository.SessionHistoryRepository.TurnDocumentRecord;
import com.talha.speakwiseai.ui.conversation.ConversationViewModel;

import org.junit.Test;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.ObjectInputStream;
import java.io.ObjectOutputStream;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Stage 2B.5.3 unit tests for Firestore turn-to-message reconstruction,
 * completed vs. active session modes, and local + Firestore pending-turn recovery.
 */
public class SessionResumeAndReconstructionTest {

    private static final long NOW_MS = 1_765_000_500_000L;

    @Test
    public void reconstruct_openingAndMultipleExchanges_preservesExactOrderAndIds() {
        ConversationSession session = makeSession("sess_multi", "ACTIVE", 2);

        // Intentionally pass out-of-order turn records to verify sorting by turnNumber ASC
        TurnDocumentRecord turn2 = spokenTurnRecord(
                "turn_222", 2, "I usually make green tea.", 3.1, NOW_MS - 40_000L,
                "Green tea is refreshing! Do you drink it hot or iced?", "COMPLETED", NOW_MS - 38_000L, 0L
        );
        TurnDocumentRecord opening = openingTurnRecord(
                "What does your typical morning look like?", NOW_MS - 120_000L
        );
        TurnDocumentRecord turn1 = spokenTurnRecord(
                "turn_111", 1, "I wake up at seven.", 2.4, NOW_MS - 80_000L,
                "Seven is a great time! What do you drink first?", "COMPLETED", NOW_MS - 78_000L, 0L
        );

        LoadedSessionResult result = SessionHistoryRepository.reconstructSessionHistory(
                session, null, Arrays.asList(turn2, opening, turn1), NOW_MS
        );

        List<ConversationMessage> msgs = result.getMessages();
        assertEquals(5, msgs.size());
        assertEquals("opening_ai", msgs.get(0).getMessageId());
        assertTrue(msgs.get(0).isOpeningQuestion());
        assertEquals(0, msgs.get(0).getSequenceIndex());

        assertEquals("turn_111_user", msgs.get(1).getMessageId());
        assertFalse(msgs.get(1).isAssistant());
        assertEquals(1, msgs.get(1).getSequenceIndex());

        assertEquals("turn_111_ai", msgs.get(2).getMessageId());
        assertTrue(msgs.get(2).isAssistant());
        assertEquals(2, msgs.get(2).getSequenceIndex());

        assertEquals("turn_222_user", msgs.get(3).getMessageId());
        assertEquals(3, msgs.get(3).getSequenceIndex());

        assertEquals("turn_222_ai", msgs.get(4).getMessageId());
        assertEquals(4, msgs.get(4).getSequenceIndex());

        assertNull(result.getRecoverableFirestoreTurn());
        assertFalse(result.isRecoverableTurnInFlight());
    }

    @Test
    public void reconstruct_failedTurnWithoutAiReply_createsUserOnlyAndRecoverableTurnWithSameId() {
        ConversationSession session = makeSession("sess_fail", "ACTIVE", 1);
        TurnDocumentRecord opening = openingTurnRecord("What dish do you love?", NOW_MS - 60_000L);
        TurnDocumentRecord failedTurn = spokenTurnRecord(
                "turn_failed_abc", 1, "I love biryani.", 2.8, NOW_MS - 20_000L,
                null, "FAILED", 0L, 0L
        );

        LoadedSessionResult result = SessionHistoryRepository.reconstructSessionHistory(
                session, null, Arrays.asList(opening, failedTurn), NOW_MS
        );

        assertEquals(2, result.getMessages().size());
        assertEquals("opening_ai", result.getMessages().get(0).getMessageId());
        assertEquals("turn_failed_abc_user", result.getMessages().get(1).getMessageId());

        // Must preserve exact Firestore turnId without generating a new one
        PendingTurn recoverable = result.getRecoverableFirestoreTurn();
        assertNotNull(recoverable);
        assertEquals("turn_failed_abc", recoverable.getClientTurnId());
        assertEquals("I love biryani.", recoverable.getUserTranscript());
        assertEquals(2.8, recoverable.getDurationSec(), 0.001);
        assertFalse(result.isRecoverableTurnInFlight());
    }

    @Test
    public void reconstruct_pendingTurnWithoutAiReply_distinguishesFreshVsStalePending() {
        ConversationSession session = makeSession("sess_pend", "ACTIVE", 1);
        TurnDocumentRecord opening = openingTurnRecord("Hello!", NOW_MS - 90_000L);

        // Fresh PENDING (5 seconds old < 30s threshold) -> inFlight = true
        TurnDocumentRecord freshPending = spokenTurnRecord(
                "turn_fresh_p", 1, "Hi there.", 1.5, NOW_MS - 5_000L,
                null, "PENDING", 0L, NOW_MS - 5_000L
        );
        LoadedSessionResult freshRes = SessionHistoryRepository.reconstructSessionHistory(
                session, null, Arrays.asList(opening, freshPending), NOW_MS
        );
        assertEquals(2, freshRes.getMessages().size());
        assertNotNull(freshRes.getRecoverableFirestoreTurn());
        assertEquals("turn_fresh_p", freshRes.getRecoverableFirestoreTurn().getClientTurnId());
        assertTrue(freshRes.isRecoverableTurnInFlight());

        // Stale PENDING (45 seconds old >= 30s threshold) -> inFlight = false (ready for retry)
        TurnDocumentRecord stalePending = spokenTurnRecord(
                "turn_stale_p", 1, "Hi there.", 1.5, NOW_MS - 45_000L,
                null, "PENDING", 0L, NOW_MS - 45_000L
        );
        LoadedSessionResult staleRes = SessionHistoryRepository.reconstructSessionHistory(
                session, null, Arrays.asList(opening, stalePending), NOW_MS
        );
        assertEquals(2, staleRes.getMessages().size());
        assertNotNull(staleRes.getRecoverableFirestoreTurn());
        assertEquals("turn_stale_p", staleRes.getRecoverableFirestoreTurn().getClientTurnId());
        assertFalse(staleRes.isRecoverableTurnInFlight());
    }

    @Test
    public void reconstruct_handlesMissingOptionalFieldsPartialCollectionAndDuplicateIds() {
        ConversationSession session = makeSession("sess_partial", "COMPLETED", 1);

        // Missing opening doc -> uses openingPromptFallback; duplicate turn doc -> deduplicated
        Map<String, Object> minimalTurn = new HashMap<>();
        minimalTurn.put("turnNumber", 1);
        minimalTurn.put("userTranscript", "Hello world");
        minimalTurn.put("aiStatus", "COMPLETED");
        minimalTurn.put("aiReply", "Hi! Nice to meet you.");

        TurnDocumentRecord dup1 = new TurnDocumentRecord("turn_doc_fallback", minimalTurn);
        TurnDocumentRecord dup2 = new TurnDocumentRecord("turn_doc_fallback", minimalTurn);

        LoadedSessionResult result = SessionHistoryRepository.reconstructSessionHistory(
                session,
                "Fallback opening question?",
                Arrays.asList(dup1, dup2),
                NOW_MS
        );

        assertEquals(3, result.getMessages().size());
        assertEquals("opening_ai", result.getMessages().get(0).getMessageId());
        assertEquals("Fallback opening question?", result.getMessages().get(0).getText());
        assertEquals("turn_doc_fallback_user", result.getMessages().get(1).getMessageId());
        assertEquals("turn_doc_fallback_ai", result.getMessages().get(2).getMessageId());
        // Completed session never produces a recoverable pending turn
        assertNull(result.getRecoverableFirestoreTurn());
    }

    @Test
    public void reconcileOnResume_localPendingPreservesClientTurnIdAndPreventsDuplicates() {
        ConversationSession activeSession = makeSession("sess_rec", "ACTIVE", 1);
        TurnDocumentRecord opening = openingTurnRecord("Opening?", NOW_MS - 60_000L);
        TurnDocumentRecord failedTurn = spokenTurnRecord(
                "turn_orig_777", 1, "My saved answer.", 3.0, NOW_MS - 15_000L,
                null, "FAILED", 0L, 0L
        );
        LoadedSessionResult loaded = SessionHistoryRepository.reconstructSessionHistory(
                activeSession, null, Arrays.asList(opening, failedTurn), NOW_MS
        );

        PendingTurn localPending = new PendingTurn(
                "sess_rec", "turn_orig_777", "My saved answer.", 3.0, NOW_MS - 15_000L
        );

        ConversationViewModel.ResumeReconciliation rec =
                ConversationViewModel.reconcilePendingTurnOnResume(loaded, localPending);

        // Exact 2 messages (opening_ai + turn_orig_777_user) — NO duplicate user message!
        assertEquals(2, rec.getMessages().size());
        assertNotNull(rec.getPendingTurn());
        assertEquals("turn_orig_777", rec.getPendingTurn().getClientTurnId());
        assertFalse(rec.isInFlightOnServer());
        assertFalse(rec.shouldClearLocalStore());
    }

    @Test
    public void reconcileOnResume_clearsStaleLocalPendingWhenBackendAlreadyCompletedTurn() {
        ConversationSession activeSession = makeSession("sess_done_turn", "ACTIVE", 1);
        TurnDocumentRecord opening = openingTurnRecord("Opening?", NOW_MS - 60_000L);
        TurnDocumentRecord completedTurn = spokenTurnRecord(
                "turn_orig_888", 1, "My answer.", 2.5, NOW_MS - 20_000L,
                "Great reply!", "COMPLETED", NOW_MS - 18_000L, 0L
        );
        LoadedSessionResult loaded = SessionHistoryRepository.reconstructSessionHistory(
                activeSession, null, Arrays.asList(opening, completedTurn), NOW_MS
        );

        PendingTurn staleLocal = new PendingTurn(
                "sess_done_turn", "turn_orig_888", "My answer.", 2.5, NOW_MS - 20_000L
        );

        ConversationViewModel.ResumeReconciliation rec =
                ConversationViewModel.reconcilePendingTurnOnResume(loaded, staleLocal);

        assertEquals(3, rec.getMessages().size());
        assertNull(rec.getPendingTurn());
        assertTrue(rec.shouldClearLocalStore());
    }

    @Test
    public void reconcileOnResume_completedSessionIsReadOnlyAndClearsLocalPending() {
        ConversationSession completed = makeSession("sess_closed", "COMPLETED", 1);
        LoadedSessionResult loaded = SessionHistoryRepository.reconstructSessionHistory(
                completed,
                null,
                Collections.singletonList(openingTurnRecord("Opening?", NOW_MS - 60_000L)),
                NOW_MS
        );
        PendingTurn leftover = new PendingTurn("sess_closed", "turn_old", "Hi", 1.0, NOW_MS - 30_000L);

        ConversationViewModel.ResumeReconciliation rec =
                ConversationViewModel.reconcilePendingTurnOnResume(loaded, leftover);

        assertNull(rec.getPendingTurn());
        assertTrue(rec.shouldClearLocalStore());
        assertFalse(ConversationViewModel.canStartNewTurn(!completed.isActive(), false, false));
        assertEquals(
                ConversationViewModel.EndSessionDecision.BLOCK_ALREADY_COMPLETED,
                ConversationViewModel.evaluateEndSessionRequest(!completed.isActive(), false, false, false)
        );
    }

    @Test
    public void loadedSessionResult_survivesSerializationForIntentTransfer() throws Exception {
        ConversationSession active = makeSession("sess_ser", "ACTIVE", 1);
        LoadedSessionResult original = SessionHistoryRepository.reconstructSessionHistory(
                active,
                null,
                Arrays.asList(
                        openingTurnRecord("Opening prompt", NOW_MS - 50_000L),
                        spokenTurnRecord("turn_ser_1", 1, "Answer", 2.0, NOW_MS - 30_000L,
                                null, "FAILED", 0L, 0L)
                ),
                NOW_MS
        );

        ByteArrayOutputStream outBytes = new ByteArrayOutputStream();
        try (ObjectOutputStream oos = new ObjectOutputStream(outBytes)) {
            oos.writeObject(original);
        }
        LoadedSessionResult restored;
        try (ObjectInputStream ois = new ObjectInputStream(
                new ByteArrayInputStream(outBytes.toByteArray()))) {
            restored = (LoadedSessionResult) ois.readObject();
        }

        assertEquals("sess_ser", restored.getSession().getSessionId());
        assertEquals(2, restored.getMessages().size());
        assertNotNull(restored.getRecoverableFirestoreTurn());
        assertEquals("turn_ser_1", restored.getRecoverableFirestoreTurn().getClientTurnId());
    }

    private static ConversationSession makeSession(String id, String status, int turnCount) {
        return new ConversationSession(
                id, "daily_routines", "Daily Routines & Habits", "Everyday Life",
                LearningTier.DEVELOPING, status, turnCount, "Preview",
                NOW_MS - 120_000L, NOW_MS - 10_000L,
                "COMPLETED".equals(status) ? NOW_MS - 10_000L : 0L
        );
    }

    private static TurnDocumentRecord openingTurnRecord(String openingText, long createdAt) {
        Map<String, Object> m = new HashMap<>();
        m.put("turnId", "opening");
        m.put("turnNumber", 0);
        m.put("userTranscript", "");
        m.put("audioDurationSec", 0.0);
        m.put("userCreatedAt", 0L);
        m.put("aiReply", openingText);
        m.put("aiStatus", "COMPLETED");
        m.put("aiCreatedAt", createdAt);
        return new TurnDocumentRecord("opening", m);
    }

    private static TurnDocumentRecord spokenTurnRecord(
            String turnId,
            int turnNumber,
            String userTranscript,
            double durationSec,
            long userCreatedAt,
            String aiReply,
            String aiStatus,
            long aiCreatedAt,
            long pendingStartedAt
    ) {
        Map<String, Object> m = new HashMap<>();
        m.put("turnId", turnId);
        m.put("turnNumber", turnNumber);
        m.put("userTranscript", userTranscript);
        m.put("audioDurationSec", durationSec);
        m.put("userCreatedAt", userCreatedAt);
        m.put("pendingStartedAt", pendingStartedAt);
        m.put("aiReply", aiReply);
        m.put("aiStatus", aiStatus);
        m.put("aiCreatedAt", aiCreatedAt);
        return new TurnDocumentRecord(turnId, m);
    }
}
