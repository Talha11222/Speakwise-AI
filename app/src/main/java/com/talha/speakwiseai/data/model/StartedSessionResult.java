package com.talha.speakwiseai.data.model;

import androidx.annotation.NonNull;

import java.io.Serializable;

/**
 * Bundles a newly created {@link ConversationSession} with its initial AI opening question.
 */
public class StartedSessionResult implements Serializable {

    @NonNull
    private final ConversationSession session;
    @NonNull
    private final ConversationMessage openingMessage;

    public StartedSessionResult(
            @NonNull ConversationSession session,
            @NonNull ConversationMessage openingMessage
    ) {
        this.session = session;
        this.openingMessage = openingMessage;
    }

    @NonNull
    public ConversationSession getSession() {
        return session;
    }

    @NonNull
    public ConversationMessage getOpeningMessage() {
        return openingMessage;
    }
}
