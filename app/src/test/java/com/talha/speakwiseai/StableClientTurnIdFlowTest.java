package com.talha.speakwiseai;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertTrue;

import androidx.annotation.NonNull;
import androidx.annotation.Nullable;
import androidx.arch.core.executor.ArchTaskExecutor;
import androidx.arch.core.executor.TaskExecutor;

import com.talha.speakwiseai.data.audio.WavAudioHelper;
import com.talha.speakwiseai.data.audio.WavAudioRecorder;
import com.talha.speakwiseai.data.local.PendingTurnStore;
import com.talha.speakwiseai.data.model.ConversationMessage;
import com.talha.speakwiseai.data.model.ConversationSession;
import com.talha.speakwiseai.data.model.ConversationTurnResult;
import com.talha.speakwiseai.data.model.LearningTier;
import com.talha.speakwiseai.data.model.PendingTurn;
import com.talha.speakwiseai.data.model.StartedSessionResult;
import com.talha.speakwiseai.data.model.TranscriptionResult;
import com.talha.speakwiseai.data.repository.AuthRepository;
import com.talha.speakwiseai.data.repository.ConversationRepository;
import com.talha.speakwiseai.ui.conversation.ConversationViewModel;

import org.junit.After;
import org.junit.Before;
import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TemporaryFolder;

import java.io.File;
import java.io.RandomAccessFile;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Checkpoint 3.3.4 unit tests verifying that Android generates one stable {@code clientTurnId}
 * before audio upload, reuses it across STT retries, persists it in {@link PendingTurnStore},
 * submits the exact same ID to `/api/v1/conversation/turn`, preserves WAV cleanup, and
 * safely skips active/in-use files during startup orphan cleanup.
 */
public class StableClientTurnIdFlowTest {

    @Rule
    public TemporaryFolder tempFolder = new TemporaryFolder();

    private static final class InMemoryPendingTurnStore implements PendingTurnStore {
        final Map<String, String> serializedBySession = new HashMap<>();

        @Override
        public void save(@NonNull PendingTurn pendingTurn) {
            serializedBySession.put(pendingTurn.getSessionId(), PendingTurnStore.toJson(pendingTurn));
        }

        @Nullable
        @Override
        public PendingTurn load(@NonNull String sessionId) {
            String raw = serializedBySession.get(sessionId);
            return PendingTurnStore.fromJsonIfValid(
                    raw,
                    sessionId,
                    System.currentTimeMillis(),
                    DEFAULT_MAX_AGE_MS
            );
        }

        @Override
        public void clear(@NonNull String sessionId) {
            serializedBySession.remove(sessionId);
        }
    }

    private static final class FakeAuthRepository extends AuthRepository {
        @SuppressWarnings("ConstantConditions")
        FakeAuthRepository() {
            super(null);
        }

        @Override
        public boolean isUserSignedIn() {
            return true;
        }
    }

    private static final class RecordingConversationRepository extends ConversationRepository {
        final List<String> sttClientTurnIds = new ArrayList<>();
        final List<String> submittedTurnClientTurnIds = new ArrayList<>();
        boolean failNextStt = false;
        boolean failNextTurn = false;

        @SuppressWarnings("ConstantConditions")
        RecordingConversationRepository() {
            super(null);
        }

        @Override
        public void transcribeAudio(
                @NonNull String sessionId,
                @Nullable String clientTurnId,
                @NonNull File wavFile,
                @NonNull TranscribeCallback callback
        ) {
            sttClientTurnIds.add(clientTurnId);
            if (failNextStt) {
                failNextStt = false;
                callback.onError("Transient network timeout");
                return;
            }
            callback.onSuccess(new TranscriptionResult(
                    sessionId,
                    "I practice speaking every morning.",
                    2.1,
                    Collections.emptyList()
            ));
        }

        @Override
        public void submitConversationTurn(
                @NonNull String sessionId,
                @NonNull String clientTurnId,
                @NonNull String userTranscript,
                double durationSec,
                @NonNull TurnCallback callback
        ) {
            submittedTurnClientTurnIds.add(clientTurnId);
            if (failNextTurn) {
                failNextTurn = false;
                callback.onError(TurnErrorType.RETRYABLE, "Temporary AI reply outage");
                return;
            }
            ConversationMessage userMsg = new ConversationMessage(
                    clientTurnId + "_user",
                    1,
                    1,
                    ConversationMessage.ROLE_USER,
                    userTranscript,
                    durationSec,
                    System.currentTimeMillis()
            );
            ConversationMessage aiMsg = new ConversationMessage(
                    clientTurnId + "_ai",
                    1,
                    2,
                    ConversationMessage.ROLE_ASSISTANT,
                    "That is a great habit!",
                    0.0,
                    System.currentTimeMillis()
            );
            callback.onSuccess(new ConversationTurnResult(
                    sessionId,
                    clientTurnId,
                    1,
                    1,
                    false,
                    userMsg,
                    aiMsg
            ));
        }
    }

    @Before
    public void setUpExecutor() {
        ArchTaskExecutor.getInstance().setDelegate(new TaskExecutor() {
            @Override
            public void executeOnDiskIO(@NonNull Runnable runnable) {
                runnable.run();
            }

            @Override
            public void postToMainThread(@NonNull Runnable runnable) {
                runnable.run();
            }

            @Override
            public boolean isMainThread() {
                return true;
            }
        });
    }

    @After
    public void tearDownExecutor() {
        ArchTaskExecutor.getInstance().setDelegate(null);
    }

    private StartedSessionResult buildStartedSession(String sessionId) {
        ConversationSession session = new ConversationSession(
                sessionId,
                "daily_routine",
                "Daily Routine",
                "Everyday",
                LearningTier.COMPETENT,
                "ACTIVE",
                0,
                "How do you start your day?",
                1_700_000_000_000L,
                1_700_000_000_000L,
                0L
        );
        ConversationMessage opening = new ConversationMessage(
                "opening_ai",
                0,
                0,
                ConversationMessage.ROLE_ASSISTANT,
                "How do you start your day?",
                0.0,
                1_700_000_000_000L
        );
        return new StartedSessionResult(session, opening);
    }

    private File createValidWav(File dir, String name) throws Exception {
        if (!dir.exists()) {
            assertTrue(dir.mkdirs());
        }
        File file = new File(dir, name);
        try (RandomAccessFile raf = new RandomAccessFile(file, "rw")) {
            WavAudioHelper.writeWavHeader(raf, 32_000L);
            raf.setLength(WavAudioHelper.WAV_HEADER_SIZE + 32_000L);
        }
        return file;
    }

    @Test
    public void uploadRetryAndTurnSubmission_useSingleStableClientTurnIdAndCleanupWav() throws Exception {
        RecordingConversationRepository repo = new RecordingConversationRepository();
        InMemoryPendingTurnStore store = new InMemoryPendingTurnStore();
        ConversationViewModel vm = new ConversationViewModel(new FakeAuthRepository(), repo);
        vm.attachPendingTurnStore(store);
        vm.initializeFromStartedSession(buildStartedSession("sess_stable_1"), "Recover pending");

        File wavFile = createValidWav(tempFolder.getRoot(), "turn_rec_1.wav");

        // 1. Initial upload fails -> WAV retained, clientTurnId generated before upload and preserved
        repo.failNextStt = true;
        vm.uploadRecordedAudio(wavFile);

        assertEquals(1, repo.sttClientTurnIds.size());
        String initialTurnId = repo.sttClientTurnIds.get(0);
        assertNotNull(initialTurnId);
        assertTrue(initialTurnId.startsWith("turn_"));
        assertEquals(initialTurnId, vm.getPendingUploadClientTurnId());
        assertTrue("WAV should stay available for retry after upload failure", wavFile.exists());
        assertTrue(repo.submittedTurnClientTurnIds.isEmpty());

        // 2. Retry upload succeeds -> reuses exact same clientTurnId, deletes WAV, chains to turn submission
        repo.failNextTurn = true;
        vm.retryPendingUpload();

        assertEquals(2, repo.sttClientTurnIds.size());
        assertEquals(initialTurnId, repo.sttClientTurnIds.get(1));
        assertFalse("WAV must be deleted after successful transcription", wavFile.exists());
        assertNull(vm.getPendingUploadClientTurnId());

        // Turn submission attempted with exact same ID and persisted in PendingTurnStore on retryable error
        assertEquals(1, repo.submittedTurnClientTurnIds.size());
        assertEquals(initialTurnId, repo.submittedTurnClientTurnIds.get(0));
        PendingTurn stored = store.load("sess_stable_1");
        assertNotNull(stored);
        assertEquals(initialTurnId, stored.getClientTurnId());

        // 3. Retry pending turn succeeds -> reuses exact same ID and clears PendingTurnStore
        vm.retryPendingTurn();
        assertEquals(2, repo.submittedTurnClientTurnIds.size());
        assertEquals(initialTurnId, repo.submittedTurnClientTurnIds.get(1));
        assertNull(store.load("sess_stable_1"));
        assertFalse(vm.hasPendingTurn());
    }

    @Test
    public void processDeathRestoration_retainsExactClientTurnIdFromPendingTurnStore() {
        RecordingConversationRepository repo = new RecordingConversationRepository();
        InMemoryPendingTurnStore store = new InMemoryPendingTurnStore();
        store.save(new PendingTurn(
                "sess_restore_1",
                "turn_before_death_99",
                "My restored transcript",
                2.5,
                System.currentTimeMillis()
        ));

        ConversationViewModel recreatedVm = new ConversationViewModel(new FakeAuthRepository(), repo);
        recreatedVm.attachPendingTurnStore(store);
        recreatedVm.initializeFromStartedSession(buildStartedSession("sess_restore_1"), "Recover pending");

        assertTrue(recreatedVm.hasPendingTurn());
        assertNotNull(recreatedVm.getPendingTurn());
        assertEquals("turn_before_death_99", recreatedVm.getPendingTurn().getClientTurnId());

        recreatedVm.retryPendingTurn();
        assertEquals(1, repo.submittedTurnClientTurnIds.size());
        assertEquals("turn_before_death_99", repo.submittedTurnClientTurnIds.get(0));
        assertNull(store.load("sess_restore_1"));
    }

    @Test
    public void cleanupOrphanedFiles_deletesStaleWavFilesButPreservesInUseFile() throws Exception {
        File cacheDir = tempFolder.newFolder("app_cache");
        File recordingsDir = new File(cacheDir, WavAudioRecorder.CACHE_SUBDIR);

        File staleWav = createValidWav(recordingsDir, "turn_stale_old.wav");
        File activeWav = createValidWav(recordingsDir, "turn_active_upload.wav");

        WavAudioRecorder.markFileInUse(activeWav);
        try {
            WavAudioRecorder.cleanupOrphanedFiles(cacheDir);
            assertFalse("Stale orphaned WAV should be cleaned up", staleWav.exists());
            assertTrue("In-use WAV must never be deleted by orphan cleanup", activeWav.exists());
        } finally {
            WavAudioRecorder.unmarkFileInUse(activeWav);
        }

        // Once unmarked, cleanup removes it safely
        WavAudioRecorder.cleanupOrphanedFiles(cacheDir);
        assertFalse(activeWav.exists());
    }
}
