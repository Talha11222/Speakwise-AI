package com.talha.speakwiseai.data.remote.api;

import android.os.Looper;

import androidx.annotation.NonNull;
import androidx.annotation.Nullable;

import com.google.android.gms.tasks.Tasks;
import com.google.firebase.auth.FirebaseAuth;
import com.google.firebase.auth.FirebaseUser;
import com.google.firebase.auth.GetTokenResult;

import java.io.IOException;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;

import okhttp3.Interceptor;
import okhttp3.Request;
import okhttp3.Response;

/**
 * OkHttp interceptor that retrieves a valid Firebase ID token on OkHttp's background thread,
 * attaches `Authorization: Bearer <token>`, performs one forced token refresh on HTTP 401,
 * and never triggers sign-out or logs token values.
 */
public class FirebaseAuthInterceptor implements Interceptor {

    private static final long TOKEN_FETCH_TIMEOUT_SECONDS = 10L;

    public interface TokenProvider {
        @Nullable
        String getValidIdToken(boolean forceRefresh) throws Exception;
    }

    public static final class NoSignedInUserException extends IOException {
        public NoSignedInUserException(@NonNull String message) {
            super(message);
        }
    }

    public static final class TokenRefreshFailedException extends IOException {
        public TokenRefreshFailedException(@NonNull String message, @Nullable Throwable cause) {
            super(message, cause);
        }
    }

    private final TokenProvider tokenProvider;

    public FirebaseAuthInterceptor() {
        this(forceRefresh -> {
            FirebaseUser user = FirebaseAuth.getInstance().getCurrentUser();
            if (user == null) {
                return null;
            }
            GetTokenResult result = Tasks.await(
                    user.getIdToken(forceRefresh),
                    TOKEN_FETCH_TIMEOUT_SECONDS,
                    TimeUnit.SECONDS
            );
            return result != null ? result.getToken() : null;
        });
    }

    public FirebaseAuthInterceptor(@NonNull TokenProvider tokenProvider) {
        this.tokenProvider = tokenProvider;
    }

    @NonNull
    @Override
    public Response intercept(@NonNull Chain chain) throws IOException {
        assertNotOnMainThread();

        Request originalRequest = chain.request();
        String encodedPath = originalRequest.url().encodedPath();

        // Public health probe does not require a Firebase Bearer token
        if (encodedPath.endsWith("/health")) {
            return chain.proceed(originalRequest);
        }

        String token = fetchTokenOrThrow(false);
        Request authenticatedRequest = originalRequest.newBuilder()
                .header("Authorization", "Bearer " + token)
                .build();

        Response response = chain.proceed(authenticatedRequest);

        // Recoverable 401 handling: attempt a single forced token refresh without signing out
        if (response.code() == 401) {
            try {
                String refreshedToken = fetchTokenOrThrow(true);
                if (!refreshedToken.equals(token)) {
                    response.close();
                    Request retriedRequest = originalRequest.newBuilder()
                            .header("Authorization", "Bearer " + refreshedToken)
                            .build();
                    return chain.proceed(retriedRequest);
                }
            } catch (IOException ignored) {
                // Return the original 401 response cleanly without logging out the user
            }
        }

        return response;
    }

    @NonNull
    private String fetchTokenOrThrow(boolean forceRefresh) throws IOException {
        try {
            String token = tokenProvider.getValidIdToken(forceRefresh);
            if (token == null || token.trim().isEmpty()) {
                throw new NoSignedInUserException(
                        "No active signed-in session. Please sign in and try again."
                );
            }
            return token.trim();
        } catch (NoSignedInUserException e) {
            throw e;
        } catch (TimeoutException e) {
            throw new TokenRefreshFailedException(
                    "Timed out refreshing authentication token. Check your connection and tap Retry.",
                    e
            );
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new TokenRefreshFailedException(
                    "Authentication check was interrupted. Please tap Retry.",
                    e
            );
        } catch (ExecutionException e) {
            throw new TokenRefreshFailedException(
                    "Unable to verify session token right now. Check your internet connection and tap Retry.",
                    e.getCause()
            );
        } catch (Exception e) {
            throw new TokenRefreshFailedException(
                    "Unable to retrieve authentication token. Please tap Retry.",
                    e
            );
        }
    }

    private static void assertNotOnMainThread() {
        try {
            Looper mainLooper = Looper.getMainLooper();
            if (mainLooper != null && Looper.myLooper() == mainLooper) {
                throw new IllegalStateException(
                        "FirebaseAuthInterceptor must never execute on the Android main thread."
                );
            }
        } catch (RuntimeException e) {
            if (e instanceof IllegalStateException) {
                throw e;
            }
            // In local JVM unit tests without Android framework mocks, Looper throws RuntimeException
        }
    }
}
