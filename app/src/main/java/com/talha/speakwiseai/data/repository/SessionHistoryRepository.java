package com.talha.speakwiseai.data.repository;

import androidx.annotation.NonNull;
import androidx.annotation.Nullable;

import com.google.firebase.auth.FirebaseAuth;
import com.google.firebase.auth.FirebaseUser;
import com.google.firebase.firestore.DocumentSnapshot;
import com.google.firebase.firestore.FirebaseFirestore;
import com.google.firebase.firestore.FirebaseFirestoreException;
import com.google.firebase.firestore.Query;
import com.talha.speakwiseai.data.model.ConversationMessage;
import com.talha.speakwiseai.data.model.ConversationSession;
import com.talha.speakwiseai.data.model.LearningTier;
import com.talha.speakwiseai.data.model.LoadedSessionResult;
import com.talha.speakwiseai.data.model.PendingTurn;

import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Read-only Cloud Firestore repository for listing the currently authenticated learner's
 * speaking sessions under {@code users/{uid}/sessions}.
 * Never performs client-side writes and never queries another user's UID.
 */
public class SessionHistoryRepository {

    public static final String COLLECTION_USERS = "users";
    public static final String COLLECTION_SESSIONS = "sessions";
    public static final String COLLECTION_TURNS = "turns";
    public static final String FIELD_UPDATED_AT = "updatedAt";
    public static final String FIELD_TURN_NUMBER = "turnNumber";
    public static final int DEFAULT_PAGE_SIZE = 15;
    public static final long STALE_PENDING_THRESHOLD_MS = 30_000L;

    public static final class SessionsPageResult {
        @NonNull
        private final List<ConversationSession> sessions;
        @Nullable
        private final DocumentSnapshot lastVisibleSnapshot;
        private final boolean hasMore;

        public SessionsPageResult(
                @NonNull List<ConversationSession> sessions,
                @Nullable DocumentSnapshot lastVisibleSnapshot,
                boolean hasMore
        ) {
            this.sessions = Collections.unmodifiableList(new ArrayList<>(sessions));
            this.lastVisibleSnapshot = lastVisibleSnapshot;
            this.hasMore = hasMore;
        }

        @NonNull
        public List<ConversationSession> getSessions() {
            return sessions;
        }

        @Nullable
        public DocumentSnapshot getLastVisibleSnapshot() {
            return lastVisibleSnapshot;
        }

        public boolean hasMore() {
            return hasMore;
        }
    }

    public interface SessionsPageCallback {
        void onSuccess(@NonNull SessionsPageResult page);

        void onError(@NonNull String errorMessage);
    }

    public interface LoadedSessionCallback {
        void onSuccess(@NonNull LoadedSessionResult result);

        void onError(@NonNull String errorMessage);
    }

    /**
     * Pure-Java representation of a Firestore turn document (`turns/{docId}`) for unit testing.
     */
    public static final class TurnDocumentRecord {
        @NonNull
        private final String documentId;
        @Nullable
        private final Map<String, Object> data;

        public TurnDocumentRecord(
                @NonNull String documentId,
                @Nullable Map<String, Object> data
        ) {
            this.documentId = documentId;
            this.data = data;
        }

        @NonNull
        public String getDocumentId() {
            return documentId;
        }

        @Nullable
        public Map<String, Object> getData() {
            return data;
        }
    }

    private final FirebaseFirestore firestore;
    private final FirebaseAuth firebaseAuth;

    public SessionHistoryRepository() {
        this(FirebaseFirestore.getInstance(), FirebaseAuth.getInstance());
    }

    public SessionHistoryRepository(
            @NonNull FirebaseFirestore firestore,
            @NonNull FirebaseAuth firebaseAuth
    ) {
        this.firestore = firestore;
        this.firebaseAuth = firebaseAuth;
    }

    /**
     * Loads one page of the signed-in user's sessions ordered by {@code updatedAt} descending.
     * Fetches {@code pageSize + 1} documents so {@code hasMore} is exact without an extra query.
     */
    public void loadSessionsPage(
            int pageSize,
            @Nullable DocumentSnapshot lastVisibleSnapshot,
            @NonNull SessionsPageCallback callback
    ) {
        FirebaseUser currentUser = firebaseAuth.getCurrentUser();
        if (currentUser == null) {
            callback.onError("Your session has expired. Please sign in again to view session history.");
            return;
        }

        int safePageSize = Math.max(1, Math.min(pageSize, 50));
        String uid = currentUser.getUid();

        Query query = firestore.collection(COLLECTION_USERS)
                .document(uid)
                .collection(COLLECTION_SESSIONS)
                .orderBy(FIELD_UPDATED_AT, Query.Direction.DESCENDING)
                .limit(safePageSize + 1L);

        if (lastVisibleSnapshot != null) {
            query = query.startAfter(lastVisibleSnapshot);
        }

        query.get()
                .addOnSuccessListener(querySnapshot -> {
                    if (querySnapshot == null) {
                        callback.onSuccess(new SessionsPageResult(
                                Collections.emptyList(),
                                lastVisibleSnapshot,
                                false
                        ));
                        return;
                    }

                    List<DocumentSnapshot> rawDocs = querySnapshot.getDocuments();
                    boolean hasMore = rawDocs.size() > safePageSize;
                    int countToTake = Math.min(rawDocs.size(), safePageSize);

                    List<ConversationSession> mappedSessions = new ArrayList<>(countToTake);
                    DocumentSnapshot nextCursor = lastVisibleSnapshot;

                    for (int i = 0; i < countToTake; i++) {
                        DocumentSnapshot doc = rawDocs.get(i);
                        nextCursor = doc;
                        ConversationSession mapped = mapDocumentMap(doc.getId(), doc.getData());
                        if (mapped != null) {
                            mappedSessions.add(mapped);
                        }
                    }

                    callback.onSuccess(new SessionsPageResult(
                            mappedSessions,
                            countToTake > 0 ? nextCursor : lastVisibleSnapshot,
                            hasMore
                    ));
                })
                .addOnFailureListener(e -> callback.onError(mapFirestoreException(e)));
    }

    /**
     * Loads a fresh copy of {@code users/{uid}/sessions/{sessionId}} and its ordered turns from
     * {@code users/{uid}/sessions/{sessionId}/turns} (`turnNumber` ascending).
     * Never writes to Firestore and never reads another user's UID.
     */
    public void loadSessionWithMessages(
            @NonNull String sessionId,
            @NonNull LoadedSessionCallback callback
    ) {
        FirebaseUser currentUser = firebaseAuth.getCurrentUser();
        if (currentUser == null) {
            callback.onError("Your session has expired. Please sign in again.");
            return;
        }

        String cleanSessionId = sessionId.trim();
        if (cleanSessionId.isEmpty()) {
            callback.onError("Invalid speaking session ID.");
            return;
        }

        String uid = currentUser.getUid();
        firestore.collection(COLLECTION_USERS)
                .document(uid)
                .collection(COLLECTION_SESSIONS)
                .document(cleanSessionId)
                .get()
                .addOnSuccessListener(sessionSnap -> {
                    if (sessionSnap == null || !sessionSnap.exists()) {
                        callback.onError("This speaking session is no longer available.");
                        return;
                    }
                    Map<String, Object> sessionData = sessionSnap.getData();
                    ConversationSession freshSession = mapDocumentMap(sessionSnap.getId(), sessionData);
                    if (freshSession == null) {
                        callback.onError("Unable to read session details.");
                        return;
                    }
                    String openingPromptFallback = sessionData != null
                            ? readString(sessionData, "openingPrompt")
                            : "";

                    sessionSnap.getReference()
                            .collection(COLLECTION_TURNS)
                            .orderBy(FIELD_TURN_NUMBER, Query.Direction.ASCENDING)
                            .get()
                            .addOnSuccessListener(turnsSnap -> {
                                List<TurnDocumentRecord> records = new ArrayList<>();
                                if (turnsSnap != null) {
                                    for (DocumentSnapshot doc : turnsSnap.getDocuments()) {
                                        records.add(new TurnDocumentRecord(doc.getId(), doc.getData()));
                                    }
                                }
                                LoadedSessionResult result = reconstructSessionHistory(
                                        freshSession,
                                        openingPromptFallback,
                                        records,
                                        System.currentTimeMillis()
                                );
                                callback.onSuccess(result);
                            })
                            .addOnFailureListener(e -> callback.onError(mapFirestoreException(e)));
                })
                .addOnFailureListener(e -> callback.onError(mapFirestoreException(e)));
    }

    /**
     * Pure-Java reconstruction of ordered {@link ConversationMessage}s and any recoverable
     * unfinished turn from Firestore turn records.
     * Matches backend {@code FirestoreSessionService.build_turn_messages} IDs and sequence indices:
     * - Opening turn (turnNumber == 0): {@code "opening_ai"}, sequenceIndex 0
     * - Spoken turn (turnNumber >= 1): {@code "<turnId>_user"} (2n - 1), and when COMPLETED with
     *   non-blank aiReply, {@code "<turnId>_ai"} (2n).
     */
    @NonNull
    public static LoadedSessionResult reconstructSessionHistory(
            @NonNull ConversationSession session,
            @Nullable String openingPromptFallback,
            @NonNull List<TurnDocumentRecord> rawRecords,
            long nowMs
    ) {
        List<TurnDocumentRecord> sorted = new ArrayList<>(rawRecords);
        Collections.sort(sorted, Comparator.comparingInt(rec -> {
            Map<String, Object> d = rec.getData();
            return d != null ? readInt(d, FIELD_TURN_NUMBER) : Integer.MAX_VALUE;
        }));

        Map<String, ConversationMessage> byId = new LinkedHashMap<>();
        PendingTurn recoverableTurn = null;
        boolean recoverableInFlight = false;
        boolean hasOpening = false;

        for (TurnDocumentRecord record : sorted) {
            Map<String, Object> data = record.getData();
            if (data == null) {
                continue;
            }
            int turnNumber = Math.max(0, readInt(data, FIELD_TURN_NUMBER));
            String aiReply = readString(data, "aiReply");
            String aiStatus = readString(data, "aiStatus");
            long aiCreatedAt = Math.max(0L, readLong(data, "aiCreatedAt"));

            if (turnNumber == 0) {
                if (!aiReply.isEmpty()) {
                    byId.put("opening_ai", new ConversationMessage(
                            "opening_ai",
                            0,
                            0,
                            ConversationMessage.ROLE_ASSISTANT,
                            aiReply,
                            0.0,
                            aiCreatedAt > 0L ? aiCreatedAt : session.getStartedAt()
                    ));
                    hasOpening = true;
                }
                continue;
            }

            String turnId = readString(data, "turnId");
            if (turnId.isEmpty()) {
                turnId = record.getDocumentId().trim();
            }
            if (turnId.isEmpty()) {
                continue;
            }

            String userTranscript = readString(data, "userTranscript");
            double durationSec = Math.max(0.0, readDouble(data, "audioDurationSec"));
            long userCreatedAt = Math.max(0L, readLong(data, "userCreatedAt"));

            if (!userTranscript.isEmpty()) {
                String userMsgId = turnId + "_user";
                byId.put(userMsgId, new ConversationMessage(
                        userMsgId,
                        turnNumber,
                        (2 * turnNumber) - 1,
                        ConversationMessage.ROLE_USER,
                        userTranscript,
                        durationSec,
                        userCreatedAt
                ));
            }

            boolean completedReply = "COMPLETED".equalsIgnoreCase(aiStatus) && !aiReply.isEmpty();
            if (completedReply) {
                String aiMsgId = turnId + "_ai";
                byId.put(aiMsgId, new ConversationMessage(
                        aiMsgId,
                        turnNumber,
                        2 * turnNumber,
                        ConversationMessage.ROLE_ASSISTANT,
                        aiReply,
                        0.0,
                        aiCreatedAt
                ));
                // Latest turn completed cleanly; clear any earlier unfinished turn candidate
                recoverableTurn = null;
                recoverableInFlight = false;
            } else if (session.isActive() && !userTranscript.isEmpty()) {
                boolean isFailed = "FAILED".equalsIgnoreCase(aiStatus);
                boolean isPending = "PENDING".equalsIgnoreCase(aiStatus);
                if (isFailed || isPending) {
                    long pendingSince = readLong(data, "pendingStartedAt");
                    if (pendingSince <= 0L) {
                        pendingSince = userCreatedAt;
                    }
                    boolean stillFreshPending = isPending
                            && pendingSince > 0L
                            && (nowMs - pendingSince) < STALE_PENDING_THRESHOLD_MS;

                    recoverableTurn = new PendingTurn(
                            session.getSessionId(),
                            turnId,
                            userTranscript,
                            durationSec,
                            userCreatedAt > 0L ? userCreatedAt : nowMs
                    );
                    recoverableInFlight = stillFreshPending;
                }
            }
        }

        // Fallback if opening turn doc is absent in a partially populated turns subcollection
        if (!hasOpening && openingPromptFallback != null && !openingPromptFallback.trim().isEmpty()) {
            List<ConversationMessage> orderedWithOpening = new ArrayList<>();
            orderedWithOpening.add(new ConversationMessage(
                    "opening_ai",
                    0,
                    0,
                    ConversationMessage.ROLE_ASSISTANT,
                    openingPromptFallback.trim(),
                    0.0,
                    session.getStartedAt()
            ));
            orderedWithOpening.addAll(byId.values());
            return new LoadedSessionResult(
                    session,
                    orderedWithOpening,
                    recoverableTurn,
                    recoverableInFlight
            );
        }

        return new LoadedSessionResult(
                session,
                new ArrayList<>(byId.values()),
                recoverableTurn,
                recoverableInFlight
        );
    }

    /**
     * Pure-Java mapper from a Firestore session document map (matching Stage 2A's
     * {@code FirestoreSessionService.create_session_with_opening} schema) to
     * {@link ConversationSession}. Handles missing optional fields safely.
     */
    @Nullable
    public static ConversationSession mapDocumentMap(
            @Nullable String fallbackDocumentId,
            @Nullable Map<String, Object> data
    ) {
        if (data == null) {
            return null;
        }

        String sessionId = readString(data, "sessionId");
        if (sessionId.isEmpty()) {
            sessionId = fallbackDocumentId != null ? fallbackDocumentId.trim() : "";
        }
        if (sessionId.isEmpty()) {
            return null;
        }

        String topicId = readString(data, "topicId");
        String topicTitle = readString(data, "topicTitle");
        if (topicTitle.isEmpty()) {
            topicTitle = "Speaking Practice";
        }

        String topicCategory = readString(data, "topicCategory");
        if (topicCategory.isEmpty()) {
            topicCategory = "General";
        }

        LearningTier learningTier = LearningTier.fromString(readString(data, "learningTier"));

        String rawStatus = readString(data, "status");
        String status = "COMPLETED".equalsIgnoreCase(rawStatus) ? "COMPLETED" : "ACTIVE";

        int turnCount = Math.max(0, readInt(data, "turnCount"));

        String preview = readString(data, "lastMessagePreview");
        if (preview.isEmpty()) {
            preview = readString(data, "openingPrompt");
        }

        long startedAt = Math.max(0L, readLong(data, "startedAt"));
        long updatedAt = Math.max(0L, readLong(data, "updatedAt"));
        if (updatedAt == 0L) {
            updatedAt = startedAt;
        }
        long endedAt = Math.max(0L, readLong(data, "endedAt"));

        return new ConversationSession(
                sessionId,
                topicId,
                topicTitle,
                topicCategory,
                learningTier,
                status,
                turnCount,
                preview,
                startedAt,
                updatedAt,
                endedAt
        );
    }

    @NonNull
    private static String readString(@NonNull Map<String, Object> data, @NonNull String key) {
        Object value = data.get(key);
        if (value instanceof String) {
            return ((String) value).trim();
        }
        return "";
    }

    private static int readInt(@NonNull Map<String, Object> data, @NonNull String key) {
        Object value = data.get(key);
        if (value instanceof Number) {
            return ((Number) value).intValue();
        }
        return 0;
    }

    private static long readLong(@NonNull Map<String, Object> data, @NonNull String key) {
        Object value = data.get(key);
        if (value instanceof Number) {
            return ((Number) value).longValue();
        }
        return 0L;
    }

    private static double readDouble(@NonNull Map<String, Object> data, @NonNull String key) {
        Object value = data.get(key);
        if (value instanceof Number) {
            return ((Number) value).doubleValue();
        }
        return 0.0;
    }

    @NonNull
    private static String mapFirestoreException(@Nullable Exception exception) {
        if (exception instanceof FirebaseFirestoreException) {
            FirebaseFirestoreException ffe = (FirebaseFirestoreException) exception;
            if (ffe.getCode() == FirebaseFirestoreException.Code.PERMISSION_DENIED) {
                return "Permission denied loading session history. Check Firestore Security Rules.";
            }
            if (ffe.getCode() == FirebaseFirestoreException.Code.UNAVAILABLE) {
                return "Unable to reach Cloud Firestore. Check your internet connection and tap Retry.";
            }
            if (ffe.getCode() == FirebaseFirestoreException.Code.UNAUTHENTICATED) {
                return "Authentication required. Please sign in again.";
            }
        }
        String message = exception != null ? exception.getLocalizedMessage() : null;
        return (message != null && !message.trim().isEmpty())
                ? message
                : "Failed to load session history. Please tap Retry.";
    }
}
