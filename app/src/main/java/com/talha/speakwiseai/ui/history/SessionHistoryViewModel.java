package com.talha.speakwiseai.ui.history;

import androidx.annotation.NonNull;
import androidx.annotation.Nullable;
import androidx.lifecycle.LiveData;
import androidx.lifecycle.MutableLiveData;
import androidx.lifecycle.ViewModel;

import com.google.firebase.firestore.DocumentSnapshot;
import com.talha.speakwiseai.data.model.ConversationSession;
import com.talha.speakwiseai.data.model.LoadedSessionResult;
import com.talha.speakwiseai.data.repository.AuthRepository;
import com.talha.speakwiseai.data.repository.SessionHistoryRepository;

import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * ViewModel managing paginated read-only session history loading, refresh,
 * Load More pagination, duplicate prevention, and UI state transitions.
 */
public class SessionHistoryViewModel extends ViewModel {

    public enum UiMode {
        INITIAL_LOADING,
        CONTENT,
        EMPTY,
        ERROR
    }

    /**
     * Pure-Java pagination & state coordinator enabling deterministic JVM unit tests
     * for cursor progression, duplicate-request guards, cross-page deduplication,
     * refresh reset, and empty/error states.
     */
    public static final class PaginationState {
        @NonNull
        private final List<ConversationSession> items = new ArrayList<>();
        @Nullable
        private Object cursorToken;
        private boolean hasMore = false;
        private boolean inFlight = false;
        private boolean initialized = false;
        @NonNull
        private UiMode uiMode = UiMode.INITIAL_LOADING;
        @Nullable
        private String errorMessage;

        public boolean beginInitialLoad() {
            if (inFlight || initialized) {
                return false;
            }
            inFlight = true;
            errorMessage = null;
            uiMode = UiMode.INITIAL_LOADING;
            return true;
        }

        public boolean beginRefresh() {
            if (inFlight) {
                return false;
            }
            inFlight = true;
            errorMessage = null;
            cursorToken = null;
            if (items.isEmpty()) {
                uiMode = UiMode.INITIAL_LOADING;
            }
            return true;
        }

        public boolean beginLoadMore() {
            if (inFlight || !hasMore || cursorToken == null) {
                return false;
            }
            inFlight = true;
            errorMessage = null;
            return true;
        }

        public void onPageLoaded(
                @NonNull List<ConversationSession> pageItems,
                @Nullable Object nextCursor,
                boolean moreAvailable,
                boolean resetExisting
        ) {
            inFlight = false;
            initialized = true;
            errorMessage = null;

            List<ConversationSession> merged = mergeSessionsDeduplicated(
                    resetExisting ? Collections.emptyList() : items,
                    pageItems
            );
            items.clear();
            items.addAll(merged);

            this.cursorToken = nextCursor;
            this.hasMore = moreAvailable && nextCursor != null;
            this.uiMode = items.isEmpty() ? UiMode.EMPTY : UiMode.CONTENT;
        }

        public void onPageFailed(@NonNull String message) {
            inFlight = false;
            errorMessage = message;
            if (items.isEmpty()) {
                uiMode = UiMode.ERROR;
            } else {
                uiMode = UiMode.CONTENT;
            }
        }

        @NonNull
        public List<ConversationSession> getItems() {
            return Collections.unmodifiableList(new ArrayList<>(items));
        }

        @Nullable
        public Object getCursorToken() {
            return cursorToken;
        }

        public boolean hasMore() {
            return hasMore;
        }

        public boolean isInFlight() {
            return inFlight;
        }

        public boolean isInitialized() {
            return initialized;
        }

        @NonNull
        public UiMode getUiMode() {
            return uiMode;
        }

        @Nullable
        public String getErrorMessage() {
            return errorMessage;
        }
    }

    private final AuthRepository authRepository;
    private final SessionHistoryRepository historyRepository;
    private final PaginationState paginationState = new PaginationState();

    private final MutableLiveData<List<ConversationSession>> sessionsState =
            new MutableLiveData<>(Collections.emptyList());
    private final MutableLiveData<UiMode> uiModeState =
            new MutableLiveData<>(UiMode.INITIAL_LOADING);
    private final MutableLiveData<Boolean> refreshingState = new MutableLiveData<>(false);
    private final MutableLiveData<Boolean> loadingMoreState = new MutableLiveData<>(false);
    private final MutableLiveData<Boolean> hasMoreState = new MutableLiveData<>(false);
    private final MutableLiveData<String> errorMessageState = new MutableLiveData<>();
    private final MutableLiveData<Boolean> openingSessionState = new MutableLiveData<>(false);
    private final MutableLiveData<LoadedSessionResult> openedSessionEvent = new MutableLiveData<>();

    private boolean openingSessionInFlight = false;

    public SessionHistoryViewModel() {
        this(new AuthRepository(), new SessionHistoryRepository());
    }

    public SessionHistoryViewModel(
            @NonNull AuthRepository authRepository,
            @NonNull SessionHistoryRepository historyRepository
    ) {
        this.authRepository = authRepository;
        this.historyRepository = historyRepository;
    }

    public boolean isUserSignedIn() {
        return authRepository.isUserSignedIn();
    }

    public LiveData<List<ConversationSession>> getSessionsState() {
        return sessionsState;
    }

    public LiveData<UiMode> getUiModeState() {
        return uiModeState;
    }

    public LiveData<Boolean> getRefreshingState() {
        return refreshingState;
    }

    public LiveData<Boolean> getLoadingMoreState() {
        return loadingMoreState;
    }

    public LiveData<Boolean> getHasMoreState() {
        return hasMoreState;
    }

    public LiveData<String> getErrorMessageState() {
        return errorMessageState;
    }

    public LiveData<Boolean> getOpeningSessionState() {
        return openingSessionState;
    }

    public LiveData<LoadedSessionResult> getOpenedSessionEvent() {
        return openedSessionEvent;
    }

    public void consumeOpenedSessionEvent() {
        openedSessionEvent.setValue(null);
    }

    public void loadInitialSessions() {
        if (!paginationState.beginInitialLoad()) {
            return;
        }
        publishState(false, false);
        fetchPage(null, true, false);
    }

    public void refreshIfInitialized() {
        if (paginationState.isInitialized() && !paginationState.isInFlight() && !openingSessionInFlight) {
            refreshSessions();
        }
    }

    public void openSession(@NonNull ConversationSession session) {
        if (openingSessionInFlight) {
            return;
        }
        openingSessionInFlight = true;
        openingSessionState.setValue(true);
        errorMessageState.setValue(null);

        historyRepository.loadSessionWithMessages(
                session.getSessionId(),
                new SessionHistoryRepository.LoadedSessionCallback() {
                    @Override
                    public void onSuccess(@NonNull LoadedSessionResult result) {
                        openingSessionInFlight = false;
                        openingSessionState.postValue(false);
                        openedSessionEvent.postValue(result);
                    }

                    @Override
                    public void onError(@NonNull String errorMessage) {
                        openingSessionInFlight = false;
                        openingSessionState.postValue(false);
                        errorMessageState.postValue(errorMessage);
                    }
                }
        );
    }

    public void refreshSessions() {
        if (!paginationState.beginRefresh()) {
            return;
        }
        boolean showRefreshBar = !paginationState.getItems().isEmpty();
        publishState(showRefreshBar, false);
        fetchPage(null, true, false);
    }

    public void loadMoreSessions() {
        if (!paginationState.beginLoadMore()) {
            return;
        }
        DocumentSnapshot cursor = paginationState.getCursorToken() instanceof DocumentSnapshot
                ? (DocumentSnapshot) paginationState.getCursorToken()
                : null;
        if (cursor == null) {
            paginationState.onPageFailed("Unable to load more sessions. Please refresh.");
            publishState(false, false);
            return;
        }
        publishState(false, true);
        fetchPage(cursor, false, true);
    }

    private void fetchPage(
            @Nullable DocumentSnapshot cursor,
            boolean resetExisting,
            boolean isLoadMore
    ) {
        historyRepository.loadSessionsPage(
                SessionHistoryRepository.DEFAULT_PAGE_SIZE,
                cursor,
                new SessionHistoryRepository.SessionsPageCallback() {
                    @Override
                    public void onSuccess(
                            @NonNull SessionHistoryRepository.SessionsPageResult page
                    ) {
                        paginationState.onPageLoaded(
                                page.getSessions(),
                                page.getLastVisibleSnapshot(),
                                page.hasMore(),
                                resetExisting
                        );
                        publishState(false, false);
                    }

                    @Override
                    public void onError(@NonNull String errorMessage) {
                        paginationState.onPageFailed(errorMessage);
                        publishState(false, false);
                    }
                }
        );
    }

    private void publishState(boolean isRefreshing, boolean isLoadingMore) {
        sessionsState.postValue(paginationState.getItems());
        uiModeState.postValue(paginationState.getUiMode());
        refreshingState.postValue(isRefreshing);
        loadingMoreState.postValue(isLoadingMore);
        hasMoreState.postValue(paginationState.hasMore());
        errorMessageState.postValue(paginationState.getErrorMessage());
    }

    /**
     * Merges session pages preserving order while deduplicating by {@code sessionId}.
     * Prevents duplicate cards if a session's {@code updatedAt} shifts across pagination boundaries.
     */
    @NonNull
    public static List<ConversationSession> mergeSessionsDeduplicated(
            @NonNull List<ConversationSession> existing,
            @NonNull List<ConversationSession> incoming
    ) {
        Map<String, ConversationSession> byId = new LinkedHashMap<>();
        for (ConversationSession s : existing) {
            if (s != null) {
                byId.put(s.getSessionId(), s);
            }
        }
        for (ConversationSession s : incoming) {
            if (s != null) {
                byId.put(s.getSessionId(), s);
            }
        }
        return new ArrayList<>(byId.values());
    }
}
