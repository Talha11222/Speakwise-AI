package com.talha.speakwiseai.ui.conversation;

import androidx.annotation.NonNull;
import androidx.lifecycle.LiveData;
import androidx.lifecycle.MutableLiveData;
import androidx.lifecycle.ViewModel;

import com.talha.speakwiseai.data.model.ConversationMessage;
import com.talha.speakwiseai.data.model.ConversationSession;
import com.talha.speakwiseai.data.model.StartedSessionResult;
import com.talha.speakwiseai.data.repository.AuthRepository;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

/**
 * ViewModel holding the active backend-created conversation session and its messages.
 * Checkpoint 2B.2 scope: displays the session header and Gemini's opening question only.
 */
public class ConversationViewModel extends ViewModel {

    private final AuthRepository authRepository;

    private final MutableLiveData<ConversationSession> sessionState = new MutableLiveData<>();
    private final MutableLiveData<List<ConversationMessage>> messagesState =
            new MutableLiveData<>(Collections.emptyList());

    public ConversationViewModel() {
        this(new AuthRepository());
    }

    public ConversationViewModel(@NonNull AuthRepository authRepository) {
        this.authRepository = authRepository;
    }

    public boolean isUserSignedIn() {
        return authRepository.isUserSignedIn();
    }

    public boolean isInitialized() {
        return sessionState.getValue() != null;
    }

    /**
     * Idempotent: ignored once a session is loaded so configuration changes keep state.
     */
    public void initializeFromStartedSession(@NonNull StartedSessionResult result) {
        if (isInitialized()) {
            return;
        }
        List<ConversationMessage> initial = new ArrayList<>();
        initial.add(result.getOpeningMessage());
        sessionState.setValue(result.getSession());
        messagesState.setValue(Collections.unmodifiableList(initial));
    }

    public LiveData<ConversationSession> getSessionState() {
        return sessionState;
    }

    public LiveData<List<ConversationMessage>> getMessagesState() {
        return messagesState;
    }
}
