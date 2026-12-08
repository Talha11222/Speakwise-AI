package com.talha.speakwiseai.data.repository;

import androidx.annotation.NonNull;
import androidx.annotation.Nullable;

import com.talha.speakwiseai.data.audio.WavAudioHelper;
import com.talha.speakwiseai.data.model.ConversationMessage;
import com.talha.speakwiseai.data.model.ConversationSession;
import com.talha.speakwiseai.data.model.ConversationTopic;
import com.talha.speakwiseai.data.model.ConversationTurnResult;
import com.talha.speakwiseai.data.model.LearningTier;
import com.talha.speakwiseai.data.model.StartedSessionResult;
import com.talha.speakwiseai.data.model.TranscriptionResult;
import com.talha.speakwiseai.data.model.WordTimestamp;
import com.talha.speakwiseai.data.remote.api.ApiClient;
import com.talha.speakwiseai.data.remote.api.ApiErrorParser;
import com.talha.speakwiseai.data.remote.api.SpeakWiseApiService;
import com.talha.speakwiseai.data.remote.api.dto.ConversationMessageDto;
import com.talha.speakwiseai.data.remote.api.dto.ConversationTurnRequestDto;
import com.talha.speakwiseai.data.remote.api.dto.ConversationTurnResponseDto;
import com.talha.speakwiseai.data.remote.api.dto.EndSessionResponseDto;
import com.talha.speakwiseai.data.remote.api.dto.HealthResponseDto;
import com.talha.speakwiseai.data.remote.api.dto.SessionSummaryDto;
import com.talha.speakwiseai.data.remote.api.dto.StartSessionRequestDto;
import com.talha.speakwiseai.data.remote.api.dto.StartSessionResponseDto;
import com.talha.speakwiseai.data.remote.api.dto.TopicDto;
import com.talha.speakwiseai.data.remote.api.dto.TopicsResponseDto;
import com.talha.speakwiseai.data.remote.api.dto.TranscribeResponseDto;
import com.talha.speakwiseai.data.remote.api.dto.WordTimestampDto;

import java.io.File;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

import okhttp3.MediaType;
import okhttp3.MultipartBody;
import okhttp3.RequestBody;
import retrofit2.Call;
import retrofit2.Callback;
import retrofit2.Response;

/**
 * Repository coordinating backend connectivity, speaking topic retrieval, and session creation.
 * Never triggers user logout on recoverable network or token errors.
 */
public class ConversationRepository {

    public interface HealthCallback {
        void onResult(boolean isOnline, @NonNull String statusMessage);
    }

    public interface TopicsCallback {
        void onSuccess(@NonNull List<ConversationTopic> topics);
        void onError(@NonNull String errorMessage);
    }

    public interface StartSessionCallback {
        void onSuccess(@NonNull StartedSessionResult result);
        void onError(@NonNull String errorMessage);
    }

    public interface TranscribeCallback {
        void onSuccess(@NonNull TranscriptionResult result);
        void onError(@NonNull String errorMessage);
    }

    public enum TurnErrorType {
        IN_FLIGHT_409,
        SESSION_CLOSED_409,
        RETRYABLE,
        NON_RETRYABLE
    }

    public interface TurnCallback {
        void onSuccess(@NonNull ConversationTurnResult result);
        void onError(@NonNull TurnErrorType errorType, @NonNull String errorMessage);
    }

    public interface EndSessionCallback {
        void onSuccess(@NonNull ConversationSession endedSession);
        void onError(@NonNull String errorMessage);
    }

    private final SpeakWiseApiService apiService;

    public ConversationRepository() {
        this(ApiClient.getInstance());
    }

    public ConversationRepository(@NonNull SpeakWiseApiService apiService) {
        this.apiService = apiService;
    }

    public void checkBackendHealth(@NonNull HealthCallback callback) {
        apiService.getHealth().enqueue(new Callback<HealthResponseDto>() {
            @Override
            public void onResponse(
                    @NonNull Call<HealthResponseDto> call,
                    @NonNull Response<HealthResponseDto> response
            ) {
                HealthResponseDto body = response.body();
                if (response.isSuccessful() && body != null && body.isHealthy()) {
                    callback.onResult(true, "Connected to SpeakWise AI Backend");
                } else {
                    callback.onResult(false, ApiErrorParser.parseHttpError(response));
                }
            }

            @Override
            public void onFailure(
                    @NonNull Call<HealthResponseDto> call,
                    @NonNull Throwable t
            ) {
                callback.onResult(false, ApiErrorParser.parseThrowable(t));
            }
        });
    }

    public void getConversationTopics(@NonNull TopicsCallback callback) {
        apiService.getTopics().enqueue(new Callback<TopicsResponseDto>() {
            @Override
            public void onResponse(
                    @NonNull Call<TopicsResponseDto> call,
                    @NonNull Response<TopicsResponseDto> response
            ) {
                TopicsResponseDto body = response.body();
                if (!response.isSuccessful() || body == null) {
                    callback.onError(ApiErrorParser.parseHttpError(response));
                    return;
                }

                List<ConversationTopic> mapped = new ArrayList<>();
                if (body.isSupportsSurpriseTopic()) {
                    mapped.add(ConversationTopic.createSurpriseTopic());
                }

                List<TopicDto> rawTopics = body.getTopics();
                if (rawTopics != null) {
                    for (TopicDto dto : rawTopics) {
                        if (dto == null
                                || dto.getTopicId() == null
                                || dto.getTitle() == null) {
                            continue;
                        }
                        List<String> tiers = dto.getRecommendedTiers() != null
                                ? dto.getRecommendedTiers()
                                : Collections.emptyList();
                        mapped.add(new ConversationTopic(
                                dto.getTopicId().trim(),
                                dto.getTitle().trim(),
                                dto.getCategory() != null ? dto.getCategory().trim() : "Practice",
                                dto.getDescription() != null ? dto.getDescription().trim() : "",
                                tiers,
                                false
                        ));
                    }
                }

                if (mapped.isEmpty()) {
                    callback.onError("No speaking topics were returned by the server.");
                    return;
                }
                callback.onSuccess(mapped);
            }

            @Override
            public void onFailure(
                    @NonNull Call<TopicsResponseDto> call,
                    @NonNull Throwable t
            ) {
                callback.onError(ApiErrorParser.parseThrowable(t));
            }
        });
    }

    public void startSession(
            @NonNull String topicId,
            @Nullable String customTopic,
            @NonNull StartSessionCallback callback
    ) {
        String cleanTopicId = topicId.trim();
        if (cleanTopicId.isEmpty()) {
            callback.onError("Please select a valid speaking topic.");
            return;
        }
        String cleanCustom = (customTopic != null && !customTopic.trim().isEmpty())
                ? customTopic.trim()
                : null;

        StartSessionRequestDto requestDto = new StartSessionRequestDto(cleanTopicId, cleanCustom);
        apiService.startSession(requestDto).enqueue(new Callback<StartSessionResponseDto>() {
            @Override
            public void onResponse(
                    @NonNull Call<StartSessionResponseDto> call,
                    @NonNull Response<StartSessionResponseDto> response
            ) {
                StartSessionResponseDto body = response.body();
                if (!response.isSuccessful() || body == null) {
                    callback.onError(ApiErrorParser.parseHttpError(response));
                    return;
                }

                StartedSessionResult mapped = mapStartedSessionResponse(body);
                if (mapped == null) {
                    callback.onError(
                            "Received an incomplete session response from the server. Please retry."
                    );
                    return;
                }
                callback.onSuccess(mapped);
            }

            @Override
            public void onFailure(
                    @NonNull Call<StartSessionResponseDto> call,
                    @NonNull Throwable t
            ) {
                callback.onError(ApiErrorParser.parseThrowable(t));
            }
        });
    }

    @Nullable
    public static StartedSessionResult mapStartedSessionResponse(
            @Nullable StartSessionResponseDto dto
    ) {
        if (dto == null || dto.getSession() == null || dto.getOpeningMessage() == null) {
            return null;
        }

        SessionSummaryDto sessionDto = dto.getSession();
        ConversationMessageDto messageDto = dto.getOpeningMessage();

        String sessionId = sessionDto.getSessionId();
        String topicId = sessionDto.getTopicId();
        String topicTitle = sessionDto.getTopicTitle();
        String openingText = messageDto.getText();

        if (sessionId == null || sessionId.trim().isEmpty()
                || topicTitle == null || topicTitle.trim().isEmpty()
                || openingText == null || openingText.trim().isEmpty()) {
            return null;
        }

        ConversationSession session = new ConversationSession(
                sessionId.trim(),
                topicId != null ? topicId.trim() : "",
                topicTitle.trim(),
                sessionDto.getTopicCategory() != null
                        ? sessionDto.getTopicCategory().trim()
                        : "Speaking Practice",
                LearningTier.fromString(sessionDto.getLearningTier()),
                sessionDto.getStatus() != null ? sessionDto.getStatus().trim() : "ACTIVE",
                sessionDto.getTurnCount(),
                sessionDto.getLastMessagePreview() != null
                        ? sessionDto.getLastMessagePreview().trim()
                        : openingText.trim(),
                sessionDto.getStartedAt(),
                sessionDto.getUpdatedAt(),
                sessionDto.getEndedAt()
        );

        String messageId = (messageDto.getMessageId() != null
                && !messageDto.getMessageId().trim().isEmpty())
                ? messageDto.getMessageId().trim()
                : "opening_ai";
        String role = (messageDto.getRole() != null && !messageDto.getRole().trim().isEmpty())
                ? messageDto.getRole().trim()
                : ConversationMessage.ROLE_ASSISTANT;

        ConversationMessage openingMessage = new ConversationMessage(
                messageId,
                messageDto.getTurnNumber(),
                messageDto.getSequenceIndex(),
                role,
                openingText.trim(),
                messageDto.getAudioDurationSec(),
                messageDto.getCreatedAt()
        );

        return new StartedSessionResult(session, openingMessage);
    }

    /**
     * Backward-compatible overload without {@code clientTurnId}.
     */
    public void transcribeAudio(
            @NonNull String sessionId,
            @NonNull File wavFile,
            @NonNull TranscribeCallback callback
    ) {
        transcribeAudio(sessionId, null, wavFile, callback);
    }

    /**
     * Validates a recorded WAV file and uploads it as `multipart/form-data` to
     * `POST /api/v1/stt/transcribe`, optionally attaching a stable {@code clientTurnId}
     * so backend audio evidence is keyed to the same turn ID later committed via
     * `/api/v1/conversation/turn`. The caller must keep {@code wavFile} intact until
     * {@code callback} finishes so OkHttp's single 401 auth retry can re-read the file if needed.
     */
    public void transcribeAudio(
            @NonNull String sessionId,
            @Nullable String clientTurnId,
            @NonNull File wavFile,
            @NonNull TranscribeCallback callback
    ) {
        String cleanSessionId = sessionId.trim();
        if (cleanSessionId.isEmpty()) {
            callback.onError("Active session is missing. Please restart the speaking session.");
            return;
        }

        WavAudioHelper.ValidationResult validation = WavAudioHelper.validateWavFile(wavFile);
        if (!validation.isValid()) {
            String msg = validation.getErrorMessage();
            callback.onError(msg != null ? msg : "Recorded audio file is invalid.");
            return;
        }

        MediaType textPlain = MediaType.parse("text/plain");
        MediaType audioWav = MediaType.parse("audio/wav");

        RequestBody sessionIdBody = RequestBody.create(cleanSessionId, textPlain);
        RequestBody clientTurnIdBody = (clientTurnId != null && !clientTurnId.trim().isEmpty())
                ? RequestBody.create(clientTurnId.trim(), textPlain)
                : null;
        RequestBody audioFileBody = RequestBody.create(wavFile, audioWav);
        MultipartBody.Part audioPart = MultipartBody.Part.createFormData(
                "audio_file",
                "utterance.wav",
                audioFileBody
        );

        apiService.transcribeAudio(sessionIdBody, clientTurnIdBody, audioPart)
                .enqueue(new Callback<TranscribeResponseDto>() {
                    @Override
                    public void onResponse(
                            @NonNull Call<TranscribeResponseDto> call,
                            @NonNull Response<TranscribeResponseDto> response
                    ) {
                        TranscribeResponseDto body = response.body();
                        if (!response.isSuccessful() || body == null) {
                            callback.onError(ApiErrorParser.parseHttpError(response));
                            return;
                        }

                        TranscriptionResult mapped = mapTranscribeResponse(body, cleanSessionId);
                        if (mapped == null) {
                            callback.onError(
                                    "No clear speech was returned by transcription. Please try speaking again."
                            );
                            return;
                        }
                        callback.onSuccess(mapped);
                    }

                    @Override
                    public void onFailure(
                            @NonNull Call<TranscribeResponseDto> call,
                            @NonNull Throwable t
                    ) {
                        callback.onError(ApiErrorParser.parseThrowable(t));
                    }
                });
    }

    @Nullable
    public static TranscriptionResult mapTranscribeResponse(
            @Nullable TranscribeResponseDto dto,
            @NonNull String fallbackSessionId
    ) {
        if (dto == null || dto.getTranscript() == null) {
            return null;
        }
        String cleanTranscript = dto.getTranscript().trim();
        if (cleanTranscript.isEmpty()) {
            return null;
        }
        String resolvedSessionId = (dto.getSessionId() != null
                && !dto.getSessionId().trim().isEmpty())
                ? dto.getSessionId().trim()
                : fallbackSessionId;

        List<WordTimestamp> mappedWords = new ArrayList<>();
        List<WordTimestampDto> rawWords = dto.getWords();
        if (rawWords != null) {
            for (WordTimestampDto item : rawWords) {
                if (item != null && item.getWord() != null && !item.getWord().trim().isEmpty()) {
                    mappedWords.add(new WordTimestamp(
                            item.getWord().trim(),
                            item.getStartSec(),
                            item.getEndSec()
                    ));
                }
            }
        }

        return new TranscriptionResult(
                resolvedSessionId,
                cleanTranscript,
                dto.getDurationSec(),
                mappedWords
        );
    }

    /**
     * Submits a transcribed user utterance to `POST /api/v1/conversation/turn` with an
     * idempotent {@code clientTurnId}. Classifies HTTP 409 into in-flight vs. closed-session
     * so callers can preserve pending turns without tight retry loops.
     */
    public void submitConversationTurn(
            @NonNull String sessionId,
            @NonNull String clientTurnId,
            @NonNull String userTranscript,
            double durationSec,
            @NonNull TurnCallback callback
    ) {
        String cleanSessionId = sessionId.trim();
        String cleanTurnId = clientTurnId.trim();
        String cleanTranscript = userTranscript.trim();

        if (cleanSessionId.isEmpty() || cleanTurnId.isEmpty() || cleanTranscript.isEmpty()) {
            callback.onError(
                    TurnErrorType.NON_RETRYABLE,
                    "Turn data is incomplete. Please record your response again."
            );
            return;
        }

        ConversationTurnRequestDto requestDto = new ConversationTurnRequestDto(
                cleanSessionId,
                cleanTurnId,
                cleanTranscript,
                durationSec
        );

        apiService.submitConversationTurn(requestDto)
                .enqueue(new Callback<ConversationTurnResponseDto>() {
                    @Override
                    public void onResponse(
                            @NonNull Call<ConversationTurnResponseDto> call,
                            @NonNull Response<ConversationTurnResponseDto> response
                    ) {
                        ConversationTurnResponseDto body = response.body();
                        if (!response.isSuccessful() || body == null) {
                            String errorMessage = ApiErrorParser.parseHttpError(response);
                            TurnErrorType type = classifyTurnHttpError(response.code(), errorMessage);
                            callback.onError(type, errorMessage);
                            return;
                        }

                        ConversationTurnResult mapped = mapTurnResponse(body);
                        if (mapped == null) {
                            callback.onError(
                                    TurnErrorType.RETRYABLE,
                                    "Received an incomplete AI reply from the server. Please tap Retry."
                            );
                            return;
                        }
                        callback.onSuccess(mapped);
                    }

                    @Override
                    public void onFailure(
                            @NonNull Call<ConversationTurnResponseDto> call,
                            @NonNull Throwable t
                    ) {
                        callback.onError(TurnErrorType.RETRYABLE, ApiErrorParser.parseThrowable(t));
                    }
                });
    }

    @NonNull
    public static TurnErrorType classifyTurnHttpError(int statusCode, @NonNull String errorMessage) {
        if (statusCode == 409) {
            String lower = errorMessage.toLowerCase(java.util.Locale.US);
            if (lower.contains("ended") || lower.contains("closed")) {
                return TurnErrorType.SESSION_CLOSED_409;
            }
            return TurnErrorType.IN_FLIGHT_409;
        }
        if (statusCode == 400 || statusCode == 403 || statusCode == 404 || statusCode == 422) {
            return TurnErrorType.NON_RETRYABLE;
        }
        // 401, 408, 429, 5xx are recoverable while preserving client_turn_id
        return TurnErrorType.RETRYABLE;
    }

    @Nullable
    public static ConversationTurnResult mapTurnResponse(@Nullable ConversationTurnResponseDto dto) {
        if (dto == null || dto.getUserMessage() == null || dto.getAiMessage() == null) {
            return null;
        }
        String sessionId = dto.getSessionId();
        String turnId = dto.getTurnId();
        ConversationMessageDto userDto = dto.getUserMessage();
        ConversationMessageDto aiDto = dto.getAiMessage();

        if (sessionId == null || sessionId.trim().isEmpty()
                || turnId == null || turnId.trim().isEmpty()
                || userDto.getText() == null || userDto.getText().trim().isEmpty()
                || aiDto.getText() == null || aiDto.getText().trim().isEmpty()) {
            return null;
        }

        String cleanTurnId = turnId.trim();
        int turnNumber = Math.max(1, dto.getTurnNumber());
        int turnCount = Math.max(turnNumber, dto.getTurnCount());

        String userMsgId = (userDto.getMessageId() != null && !userDto.getMessageId().trim().isEmpty())
                ? userDto.getMessageId().trim()
                : cleanTurnId + "_user";
        String aiMsgId = (aiDto.getMessageId() != null && !aiDto.getMessageId().trim().isEmpty())
                ? aiDto.getMessageId().trim()
                : cleanTurnId + "_ai";

        ConversationMessage userMessage = new ConversationMessage(
                userMsgId,
                userDto.getTurnNumber() > 0 ? userDto.getTurnNumber() : turnNumber,
                userDto.getSequenceIndex(),
                ConversationMessage.ROLE_USER,
                userDto.getText().trim(),
                userDto.getAudioDurationSec(),
                userDto.getCreatedAt()
        );

        ConversationMessage aiMessage = new ConversationMessage(
                aiMsgId,
                aiDto.getTurnNumber() > 0 ? aiDto.getTurnNumber() : turnNumber,
                aiDto.getSequenceIndex(),
                ConversationMessage.ROLE_ASSISTANT,
                aiDto.getText().trim(),
                aiDto.getAudioDurationSec(),
                aiDto.getCreatedAt()
        );

        return new ConversationTurnResult(
                sessionId.trim(),
                cleanTurnId,
                turnNumber,
                turnCount,
                dto.isIdempotentReplay(),
                userMessage,
                aiMessage
        );
    }

    /**
     * Ends an active speaking session via FastAPI's idempotent, transactional
     * `POST /api/v1/conversation/session/{session_id}/end` endpoint.
     */
    public void endSession(
            @NonNull String sessionId,
            @NonNull EndSessionCallback callback
    ) {
        String cleanSessionId = sessionId.trim();
        if (cleanSessionId.isEmpty()) {
            callback.onError("Active session is missing. Unable to end session.");
            return;
        }

        apiService.endSession(cleanSessionId).enqueue(new Callback<EndSessionResponseDto>() {
            @Override
            public void onResponse(
                    @NonNull Call<EndSessionResponseDto> call,
                    @NonNull Response<EndSessionResponseDto> response
            ) {
                EndSessionResponseDto body = response.body();
                if (!response.isSuccessful() || body == null) {
                    callback.onError(ApiErrorParser.parseHttpError(response));
                    return;
                }

                ConversationSession mapped = mapEndSessionResponse(body);
                if (mapped == null) {
                    callback.onError(
                            "Received an incomplete session completion response from the server. Please retry."
                    );
                    return;
                }
                callback.onSuccess(mapped);
            }

            @Override
            public void onFailure(
                    @NonNull Call<EndSessionResponseDto> call,
                    @NonNull Throwable t
            ) {
                callback.onError(ApiErrorParser.parseThrowable(t));
            }
        });
    }

    @Nullable
    public static ConversationSession mapEndSessionResponse(@Nullable EndSessionResponseDto dto) {
        if (dto == null || dto.getSession() == null) {
            return null;
        }
        SessionSummaryDto sessionDto = dto.getSession();
        String sessionId = sessionDto.getSessionId();
        String topicTitle = sessionDto.getTopicTitle();
        if (sessionId == null || sessionId.trim().isEmpty()
                || topicTitle == null || topicTitle.trim().isEmpty()) {
            return null;
        }

        return new ConversationSession(
                sessionId.trim(),
                sessionDto.getTopicId() != null ? sessionDto.getTopicId().trim() : "",
                topicTitle.trim(),
                sessionDto.getTopicCategory() != null
                        ? sessionDto.getTopicCategory().trim()
                        : "Speaking Practice",
                LearningTier.fromString(sessionDto.getLearningTier()),
                sessionDto.getStatus() != null ? sessionDto.getStatus().trim() : "COMPLETED",
                sessionDto.getTurnCount(),
                sessionDto.getLastMessagePreview() != null
                        ? sessionDto.getLastMessagePreview().trim()
                        : "",
                sessionDto.getStartedAt(),
                sessionDto.getUpdatedAt(),
                sessionDto.getEndedAt()
        );
    }
}
