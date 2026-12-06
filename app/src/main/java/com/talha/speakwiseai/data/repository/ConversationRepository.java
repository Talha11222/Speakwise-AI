package com.talha.speakwiseai.data.repository;

import androidx.annotation.NonNull;
import androidx.annotation.Nullable;

import com.talha.speakwiseai.data.audio.WavAudioHelper;
import com.talha.speakwiseai.data.model.ConversationMessage;
import com.talha.speakwiseai.data.model.ConversationSession;
import com.talha.speakwiseai.data.model.ConversationTopic;
import com.talha.speakwiseai.data.model.LearningTier;
import com.talha.speakwiseai.data.model.StartedSessionResult;
import com.talha.speakwiseai.data.model.TranscriptionResult;
import com.talha.speakwiseai.data.model.WordTimestamp;
import com.talha.speakwiseai.data.remote.api.ApiClient;
import com.talha.speakwiseai.data.remote.api.ApiErrorParser;
import com.talha.speakwiseai.data.remote.api.SpeakWiseApiService;
import com.talha.speakwiseai.data.remote.api.dto.ConversationMessageDto;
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
     * Validates a recorded WAV file and uploads it as `multipart/form-data` to
     * `POST /api/v1/stt/transcribe`. The caller must keep {@code wavFile} intact until
     * {@code callback} finishes so OkHttp's single 401 auth retry can re-read the file if needed.
     */
    public void transcribeAudio(
            @NonNull String sessionId,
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
        RequestBody audioFileBody = RequestBody.create(wavFile, audioWav);
        MultipartBody.Part audioPart = MultipartBody.Part.createFormData(
                "audio_file",
                "utterance.wav",
                audioFileBody
        );

        apiService.transcribeAudio(sessionIdBody, audioPart)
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
}
