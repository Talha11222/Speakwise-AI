package com.talha.speakwiseai.data.remote.api;

import androidx.annotation.NonNull;
import androidx.annotation.Nullable;

import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;

import java.io.IOException;
import java.net.ConnectException;
import java.net.SocketTimeoutException;
import java.net.UnknownHostException;

import okhttp3.ResponseBody;
import retrofit2.Response;

/**
 * Translates HTTP error responses and network exceptions into user-friendly, privacy-safe messages.
 */
public final class ApiErrorParser {

    private ApiErrorParser() {
        // Utility class
    }

    @NonNull
    public static String parseHttpError(@NonNull Response<?> response) {
        int code = response.code();
        String serverDetail = extractDetailMessage(response.errorBody());

        if (code == 401) {
            return "Session verification failed (401). Please check your connection and tap Retry.";
        }
        if (code == 403) {
            return serverDetail != null
                    ? serverDetail
                    : "You do not have permission to perform this action.";
        }
        if (code == 429) {
            return serverDetail != null
                    ? serverDetail
                    : "Rate limit reached. Please wait a few seconds and try again.";
        }
        if (code >= 500) {
            return serverDetail != null
                    ? serverDetail
                    : "SpeakWise AI backend service is temporarily unavailable (" + code + ").";
        }
        if (serverDetail != null) {
            return serverDetail;
        }
        return "Request failed with status code " + code + ".";
    }

    @NonNull
    public static String parseThrowable(@Nullable Throwable throwable) {
        if (throwable instanceof FirebaseAuthInterceptor.NoSignedInUserException
                || throwable instanceof FirebaseAuthInterceptor.TokenRefreshFailedException) {
            String msg = throwable.getMessage();
            if (msg != null && !msg.trim().isEmpty()) {
                return msg;
            }
        }
        if (throwable instanceof ConnectException) {
            return "Cannot reach SpeakWise AI backend. Ensure the FastAPI server is running and connected, then tap Retry.";
        }
        if (throwable instanceof SocketTimeoutException) {
            return "Connection to SpeakWise AI backend timed out. Please tap Retry.";
        }
        if (throwable instanceof UnknownHostException) {
            return "Unable to resolve backend host. Check your network connection and tap Retry.";
        }
        if (throwable instanceof IOException) {
            return "Network error communicating with SpeakWise AI backend. Please tap Retry.";
        }
        return "An unexpected error occurred. Please try again.";
    }

    @Nullable
    private static String extractDetailMessage(@Nullable ResponseBody errorBody) {
        if (errorBody == null) {
            return null;
        }
        try {
            String raw = errorBody.string();
            if (raw.trim().isEmpty()) {
                return null;
            }
            JsonElement parsed = JsonParser.parseString(raw);
            if (parsed.isJsonObject()) {
                JsonObject obj = parsed.getAsJsonObject();
                if (obj.has("detail") && obj.get("detail").isJsonPrimitive()) {
                    String detail = obj.get("detail").getAsString().trim();
                    if (!detail.isEmpty() && detail.length() <= 240) {
                        return detail;
                    }
                }
            }
        } catch (Exception ignored) {
            // Fall back to status-based message without logging raw payload
        }
        return null;
    }
}
