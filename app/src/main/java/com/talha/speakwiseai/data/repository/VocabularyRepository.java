package com.talha.speakwiseai.data.repository;

import androidx.annotation.NonNull;
import androidx.annotation.Nullable;

import com.talha.speakwiseai.data.remote.api.ApiClient;
import com.talha.speakwiseai.data.remote.api.ApiErrorParser;
import com.talha.speakwiseai.data.remote.api.SpeakWiseApiService;
import com.talha.speakwiseai.data.remote.api.dto.AcknowledgeWordRequestDto;
import com.talha.speakwiseai.data.remote.api.dto.WordOfFiveHoursResponseDto;

import retrofit2.Call;
import retrofit2.Callback;
import retrofit2.Response;

/**
 * Repository for the "Word of 5 Hours" rotation and learnt-words endpoints.
 */
public class VocabularyRepository {

    public interface RequestHandle {
        void cancel();
    }

    public interface ResultCallback {
        void onSuccess(@NonNull WordOfFiveHoursResponseDto data);

        void onError(@NonNull String message);
    }

    private final SpeakWiseApiService apiService;

    public VocabularyRepository() {
        this(ApiClient.getInstance());
    }

    public VocabularyRepository(@NonNull SpeakWiseApiService apiService) {
        this.apiService = apiService;
    }

    @NonNull
    public RequestHandle getWordOfFiveHours(@NonNull ResultCallback callback) {
        Call<WordOfFiveHoursResponseDto> call = apiService.getWordOfFiveHours();
        enqueueWordCall(call, callback);
        return call::cancel;
    }

    @NonNull
    public RequestHandle acknowledgeWordOfFiveHours(
            @Nullable String slotId,
            @Nullable String word,
            @NonNull ResultCallback callback
    ) {
        Call<WordOfFiveHoursResponseDto> call = apiService.acknowledgeWordOfFiveHours(
                new AcknowledgeWordRequestDto(slotId, word)
        );
        enqueueWordCall(call, callback);
        return call::cancel;
    }

    private void enqueueWordCall(
            @NonNull Call<WordOfFiveHoursResponseDto> call,
            @NonNull ResultCallback callback
    ) {
        call.enqueue(new Callback<WordOfFiveHoursResponseDto>() {
            @Override
            public void onResponse(
                    @NonNull Call<WordOfFiveHoursResponseDto> call,
                    @NonNull Response<WordOfFiveHoursResponseDto> response
            ) {
                if (call.isCanceled()) {
                    return;
                }
                WordOfFiveHoursResponseDto body = response.body();
                if (response.isSuccessful() && body != null && !body.getWord().isEmpty()) {
                    callback.onSuccess(body);
                } else if (response.isSuccessful()) {
                    callback.onError("Received an incomplete vocabulary response.");
                } else {
                    callback.onError(ApiErrorParser.parseHttpError(response));
                }
            }

            @Override
            public void onFailure(
                    @NonNull Call<WordOfFiveHoursResponseDto> call,
                    @NonNull Throwable t
            ) {
                if (call.isCanceled()) {
                    return;
                }
                callback.onError(ApiErrorParser.parseThrowable(t));
            }
        });
    }
}
