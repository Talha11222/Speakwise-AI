package com.talha.speakwiseai.data.model;

import androidx.annotation.NonNull;
import androidx.annotation.Nullable;

import java.io.Serializable;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

/**
 * Bundles an existing {@link ConversationSession} loaded read-only from Firestore
 * with its reconstructed ordered {@link ConversationMessage} history and any
 * recoverable unfinished turn found in Firestore.
 */
public class LoadedSessionResult implements Serializable {

    @NonNull
    private final ConversationSession session;
    @NonNull
    private final List<ConversationMessage> messages;
    @Nullable
    private final PendingTurn recoverableFirestoreTurn;
    private final boolean recoverableTurnInFlight;

    public LoadedSessionResult(
            @NonNull ConversationSession session,
            @NonNull List<ConversationMessage> messages,
            @Nullable PendingTurn recoverableFirestoreTurn,
            boolean recoverableTurnInFlight
    ) {
        this.session = session;
        this.messages = Collections.unmodifiableList(new ArrayList<>(messages));
        this.recoverableFirestoreTurn = recoverableFirestoreTurn;
        this.recoverableTurnInFlight = recoverableTurnInFlight;
    }

    @NonNull
    public ConversationSession getSession() {
        return session;
    }

    @NonNull
    public List<ConversationMessage> getMessages() {
        return messages;
    }

    @Nullable
    public PendingTurn getRecoverableFirestoreTurn() {
        return recoverableFirestoreTurn;
    }

    public boolean isRecoverableTurnInFlight() {
        return recoverableTurnInFlight;
    }
}
