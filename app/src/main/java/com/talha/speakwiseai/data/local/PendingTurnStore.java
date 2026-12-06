package com.talha.speakwiseai.data.local;

import android.content.Context;
import android.content.SharedPreferences;

import androidx.annotation.NonNull;
import androidx.annotation.Nullable;

import com.google.gson.Gson;
import com.google.gson.JsonSyntaxException;
import com.talha.speakwiseai.data.model.PendingTurn;

/**
 * Lightweight, credential-free persistence for a {@link PendingTurn} so an interrupted
 * conversation turn can be recovered with the exact same {@code client_turn_id} after
 * Android process death.
 */
public interface PendingTurnStore {

    long DEFAULT_MAX_AGE_MS = 24L * 60L * 60L * 1000L; // 24 hours

    void save(@NonNull PendingTurn pendingTurn);

    @Nullable
    PendingTurn load(@NonNull String sessionId);

    void clear(@NonNull String sessionId);

    /**
     * Serializes a {@link PendingTurn} into compact JSON (no tokens, UIDs, or credentials).
     */
    @NonNull
    static String toJson(@NonNull PendingTurn pendingTurn) {
        return new Gson().toJson(pendingTurn);
    }

    /**
     * Parses a persisted {@link PendingTurn} and validates required fields and freshness.
     */
    @Nullable
    static PendingTurn fromJsonIfValid(
            @Nullable String rawJson,
            @NonNull String expectedSessionId,
            long nowMs,
            long maxAgeMs
    ) {
        if (rawJson == null || rawJson.trim().isEmpty()) {
            return null;
        }
        try {
            PendingTurn parsed = new Gson().fromJson(rawJson, PendingTurn.class);
            if (parsed == null
                    || parsed.getSessionId().trim().isEmpty()
                    || !expectedSessionId.equals(parsed.getSessionId())
                    || parsed.getClientTurnId().trim().isEmpty()
                    || parsed.getUserTranscript().trim().isEmpty()) {
                return null;
            }
            if (parsed.getCreatedAtMs() > 0L && (nowMs - parsed.getCreatedAtMs()) > maxAgeMs) {
                return null;
            }
            return parsed;
        } catch (JsonSyntaxException | NullPointerException e) {
            return null;
        }
    }

    /**
     * App-private {@link SharedPreferences} implementation (`Context.MODE_PRIVATE`).
     */
    final class SharedPrefsStore implements PendingTurnStore {

        private static final String PREFS_NAME = "speakwise_pending_turns";
        private static final String KEY_PREFIX = "pending_turn_";

        private final SharedPreferences prefs;

        public SharedPrefsStore(@NonNull Context context) {
            this.prefs = context.getApplicationContext()
                    .getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE);
        }

        @Override
        public void save(@NonNull PendingTurn pendingTurn) {
            prefs.edit()
                    .putString(keyFor(pendingTurn.getSessionId()), toJson(pendingTurn))
                    .apply();
        }

        @Override
        @Nullable
        public PendingTurn load(@NonNull String sessionId) {
            String key = keyFor(sessionId);
            String raw = prefs.getString(key, null);
            if (raw == null) {
                return null;
            }
            PendingTurn valid = fromJsonIfValid(
                    raw,
                    sessionId,
                    System.currentTimeMillis(),
                    DEFAULT_MAX_AGE_MS
            );
            if (valid == null) {
                prefs.edit().remove(key).apply();
            }
            return valid;
        }

        @Override
        public void clear(@NonNull String sessionId) {
            prefs.edit().remove(keyFor(sessionId)).apply();
        }

        @NonNull
        private static String keyFor(@NonNull String sessionId) {
            return KEY_PREFIX + sessionId.trim();
        }
    }
}
