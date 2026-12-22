package com.talha.speakwiseai.data.repository;

import androidx.annotation.NonNull;
import androidx.annotation.Nullable;

import com.talha.speakwiseai.data.remote.api.ApiClient;
import com.talha.speakwiseai.data.remote.api.ApiErrorParser;
import com.talha.speakwiseai.data.remote.api.SpeakWiseApiService;
import com.talha.speakwiseai.data.remote.api.dto.AssessmentReportResponseDto;
import com.talha.speakwiseai.data.remote.api.dto.AssessmentStatusResponseDto;
import com.talha.speakwiseai.data.remote.api.dto.AssessmentTriggerResponseDto;
import com.talha.speakwiseai.data.remote.api.dto.PersonalizedExerciseDto;
import com.talha.speakwiseai.data.remote.api.dto.PersonalizedExercisePlanResponseDto;
import com.talha.speakwiseai.data.remote.api.dto.SpeakingDrillEvaluationResponseDto;
import com.talha.speakwiseai.util.Resource;

import com.google.gson.Gson;

import java.io.File;
import java.util.Locale;

import okhttp3.MediaType;
import okhttp3.MultipartBody;
import okhttp3.RequestBody;

import retrofit2.Call;
import retrofit2.Callback;
import retrofit2.Response;

/**
 * Repository coordinating backend speaking-assessment endpoints:
 * - `POST /api/v1/assessment/session/{session_id}`
 * - `GET  /api/v1/assessment/session/{session_id}/status`
 * - `GET  /api/v1/assessment/session/{session_id}`
 *
 * Reuses {@link ApiClient} (with {@link com.talha.speakwiseai.data.remote.api.FirebaseAuthInterceptor})
 * and {@link ApiErrorParser}. Never automatically retries POST requests and never fabricates scores.
 */
public class AssessmentRepository {

    public interface RequestHandle {
        void cancel();
    }

    public enum AssessmentErrorKind {
        NONE,
        NOT_FOUND_404,
        UNAUTHORIZED_401,
        FORBIDDEN_403,
        CONFLICT_NOT_READY_409,
        CONFLICT_MAX_ATTEMPTS_409,
        CONFLICT_FAILED_409,
        CONFLICT_OTHER_409,
        UNPROCESSABLE_422,
        NETWORK_ERROR,
        MALFORMED_RESPONSE,
        SERVER_OR_OTHER_ERROR
    }

    /**
     * Wraps {@link Resource} with preserved HTTP status code and classified error kind
     * so callers can distinguish 404, 409 variants, 401/403, and network errors cleanly.
     */
    public static final class AssessmentResult<T> {
        @NonNull
        private final Resource<T> resource;
        private final int httpStatusCode;
        @NonNull
        private final AssessmentErrorKind errorKind;

        private AssessmentResult(
                @NonNull Resource<T> resource,
                int httpStatusCode,
                @NonNull AssessmentErrorKind errorKind
        ) {
            this.resource = resource;
            this.httpStatusCode = httpStatusCode;
            this.errorKind = errorKind;
        }

        @NonNull
        public static <T> AssessmentResult<T> success(@NonNull T data, int httpStatusCode) {
            return new AssessmentResult<>(
                    Resource.success(data),
                    httpStatusCode,
                    AssessmentErrorKind.NONE
            );
        }

        @NonNull
        public static <T> AssessmentResult<T> error(
                @NonNull String message,
                int httpStatusCode,
                @NonNull AssessmentErrorKind errorKind
        ) {
            return new AssessmentResult<>(
                    Resource.error(message, null),
                    httpStatusCode,
                    errorKind
            );
        }

        @NonNull
        public Resource<T> getResource() {
            return resource;
        }

        public boolean isSuccess() {
            return resource.getStatus() == Resource.Status.SUCCESS && resource.getData() != null;
        }

        @Nullable
        public T getData() {
            return resource.getData();
        }

        @Nullable
        public String getMessage() {
            return resource.getMessage();
        }

        public int getHttpStatusCode() {
            return httpStatusCode;
        }

        @NonNull
        public AssessmentErrorKind getErrorKind() {
            return errorKind;
        }
    }

    public interface ResultCallback<T> {
        void onResult(@NonNull AssessmentResult<T> result);
    }

    private final SpeakWiseApiService apiService;

    public AssessmentRepository() {
        this(ApiClient.getInstance());
    }

    public AssessmentRepository(@NonNull SpeakWiseApiService apiService) {
        this.apiService = apiService;
    }

    @NonNull
    public RequestHandle requestSessionAssessment(
            @NonNull String sessionId,
            @NonNull ResultCallback<AssessmentTriggerResponseDto> callback
    ) {
        String cleanId = sessionId.trim();
        if (cleanId.isEmpty()) {
            callback.onResult(AssessmentResult.error(
                    "Session ID is required to request an assessment.",
                    0,
                    AssessmentErrorKind.UNPROCESSABLE_422
            ));
            return () -> {};
        }

        Call<AssessmentTriggerResponseDto> call = apiService.requestSessionAssessment(cleanId);
        call.enqueue(new Callback<AssessmentTriggerResponseDto>() {
            @Override
            public void onResponse(
                    @NonNull Call<AssessmentTriggerResponseDto> call,
                    @NonNull Response<AssessmentTriggerResponseDto> response
            ) {
                if (call.isCanceled()) {
                    return;
                }
                AssessmentTriggerResponseDto body = response.body();
                if (response.isSuccessful()) {
                    if (body == null || isBlank(body.getStatus()) || isBlank(body.getSessionId())) {
                        callback.onResult(AssessmentResult.error(
                                "Received an incomplete assessment trigger response from backend.",
                                response.code(),
                                AssessmentErrorKind.MALFORMED_RESPONSE
                        ));
                    } else {
                        callback.onResult(AssessmentResult.success(body, response.code()));
                    }
                    return;
                }
                callback.onResult(buildHttpErrorResult(response));
            }

            @Override
            public void onFailure(
                    @NonNull Call<AssessmentTriggerResponseDto> call,
                    @NonNull Throwable t
            ) {
                if (call.isCanceled()) {
                    return;
                }
                callback.onResult(AssessmentResult.error(
                        ApiErrorParser.parseThrowable(t),
                        0,
                        AssessmentErrorKind.NETWORK_ERROR
                ));
            }
        });
        return call::cancel;
    }

    @NonNull
    public RequestHandle getAssessmentStatus(
            @NonNull String sessionId,
            @NonNull ResultCallback<AssessmentStatusResponseDto> callback
    ) {
        String cleanId = sessionId.trim();
        if (cleanId.isEmpty()) {
            callback.onResult(AssessmentResult.error(
                    "Session ID is required to check assessment status.",
                    0,
                    AssessmentErrorKind.UNPROCESSABLE_422
            ));
            return () -> {};
        }

        Call<AssessmentStatusResponseDto> call = apiService.getAssessmentStatus(cleanId);
        call.enqueue(new Callback<AssessmentStatusResponseDto>() {
            @Override
            public void onResponse(
                    @NonNull Call<AssessmentStatusResponseDto> call,
                    @NonNull Response<AssessmentStatusResponseDto> response
            ) {
                if (call.isCanceled()) {
                    return;
                }
                AssessmentStatusResponseDto body = response.body();
                if (response.isSuccessful()) {
                    if (body == null || isBlank(body.getStatus()) || isBlank(body.getSessionId())) {
                        callback.onResult(AssessmentResult.error(
                                "Received an incomplete assessment status response from backend.",
                                response.code(),
                                AssessmentErrorKind.MALFORMED_RESPONSE
                        ));
                    } else {
                        callback.onResult(AssessmentResult.success(body, response.code()));
                    }
                    return;
                }
                callback.onResult(buildHttpErrorResult(response));
            }

            @Override
            public void onFailure(
                    @NonNull Call<AssessmentStatusResponseDto> call,
                    @NonNull Throwable t
            ) {
                if (call.isCanceled()) {
                    return;
                }
                callback.onResult(AssessmentResult.error(
                        ApiErrorParser.parseThrowable(t),
                        0,
                        AssessmentErrorKind.NETWORK_ERROR
                ));
            }
        });
        return call::cancel;
    }

    @NonNull
    public RequestHandle getAssessmentReport(
            @NonNull String sessionId,
            @NonNull ResultCallback<AssessmentReportResponseDto> callback
    ) {
        String cleanId = sessionId.trim();
        if (cleanId.isEmpty()) {
            callback.onResult(AssessmentResult.error(
                    "Session ID is required to load the assessment report.",
                    0,
                    AssessmentErrorKind.UNPROCESSABLE_422
            ));
            return () -> {};
        }

        Call<AssessmentReportResponseDto> call = apiService.getAssessmentReport(cleanId);
        call.enqueue(new Callback<AssessmentReportResponseDto>() {
            @Override
            public void onResponse(
                    @NonNull Call<AssessmentReportResponseDto> call,
                    @NonNull Response<AssessmentReportResponseDto> response
            ) {
                if (call.isCanceled()) {
                    return;
                }
                AssessmentReportResponseDto body = response.body();
                if (response.isSuccessful()) {
                    if (body == null || isBlank(body.getStatus()) || isBlank(body.getSessionId())) {
                        callback.onResult(AssessmentResult.error(
                                "Received an incomplete assessment report from backend.",
                                response.code(),
                                AssessmentErrorKind.MALFORMED_RESPONSE
                        ));
                    } else {
                        callback.onResult(AssessmentResult.success(body, response.code()));
                    }
                    return;
                }
                callback.onResult(buildHttpErrorResult(response));
            }

            @Override
            public void onFailure(
                    @NonNull Call<AssessmentReportResponseDto> call,
                    @NonNull Throwable t
            ) {
                if (call.isCanceled()) {
                    return;
                }
                callback.onResult(AssessmentResult.error(
                        ApiErrorParser.parseThrowable(t),
                        0,
                        AssessmentErrorKind.NETWORK_ERROR
                ));
            }
        });
        return call::cancel;
    }

    @NonNull
    public RequestHandle getPersonalizedExercises(
            @NonNull String sessionId,
            @NonNull ResultCallback<PersonalizedExercisePlanResponseDto> callback
    ) {
        String cleanId = sessionId.trim();
        if (cleanId.isEmpty()) {
            callback.onResult(AssessmentResult.error(
                    "Session ID is required to load personalized exercises.",
                    0,
                    AssessmentErrorKind.UNPROCESSABLE_422
            ));
            return () -> {};
        }

        Call<PersonalizedExercisePlanResponseDto> call =
                apiService.getPersonalizedExercises(cleanId);
        call.enqueue(new Callback<PersonalizedExercisePlanResponseDto>() {
            @Override
            public void onResponse(
                    @NonNull Call<PersonalizedExercisePlanResponseDto> call,
                    @NonNull Response<PersonalizedExercisePlanResponseDto> response
            ) {
                if (call.isCanceled()) {
                    return;
                }
                PersonalizedExercisePlanResponseDto body = response.body();
                if (response.isSuccessful()) {
                    if (body == null || isBlank(body.getSessionId()) || body.getExercises().isEmpty()) {
                        callback.onResult(AssessmentResult.error(
                                "Received an incomplete exercise plan from backend.",
                                response.code(),
                                AssessmentErrorKind.MALFORMED_RESPONSE
                        ));
                    } else {
                        callback.onResult(AssessmentResult.success(body, response.code()));
                    }
                    return;
                }
                callback.onResult(buildHttpErrorResult(response));
            }

            @Override
            public void onFailure(
                    @NonNull Call<PersonalizedExercisePlanResponseDto> call,
                    @NonNull Throwable t
            ) {
                if (call.isCanceled()) {
                    return;
                }
                callback.onResult(AssessmentResult.error(
                        ApiErrorParser.parseThrowable(t),
                        0,
                        AssessmentErrorKind.NETWORK_ERROR
                ));
            }
        });
        return call::cancel;
    }

    @NonNull
    public RequestHandle evaluateSpeakingDrill(
            @NonNull File audioFile,
            @NonNull PersonalizedExerciseDto exercise,
            @NonNull ResultCallback<SpeakingDrillEvaluationResponseDto> callback
    ) {
        if (!audioFile.exists() || audioFile.length() <= 0L) {
            callback.onResult(AssessmentResult.error(
                    "Recorded audio file is missing or empty.",
                    0,
                    AssessmentErrorKind.UNPROCESSABLE_422
            ));
            return () -> {};
        }

        String exerciseId = exercise.getExerciseId() != null ? exercise.getExerciseId().trim() : "";
        String dimension = exercise.getTargetDimension() != null ? exercise.getTargetDimension().trim() : "";
        if (exerciseId.isEmpty() || dimension.isEmpty()) {
            callback.onResult(AssessmentResult.error(
                    "Exercise metadata is incomplete.",
                    0,
                    AssessmentErrorKind.UNPROCESSABLE_422
            ));
            return () -> {};
        }

        MediaType textPlain = MediaType.parse("text/plain");
        MediaType audioWav = MediaType.parse("audio/wav");

        RequestBody exerciseIdBody = RequestBody.create(exerciseId, textPlain);
        RequestBody dimensionBody = RequestBody.create(dimension, textPlain);
        RequestBody targetsBody = RequestBody.create(
                new Gson().toJson(exercise.getPracticeTargets()), textPlain
        );
        RequestBody minWordsBody = RequestBody.create(
                String.valueOf(exercise.getMinWords()), textPlain
        );
        RequestBody audioBody = RequestBody.create(audioFile, audioWav);
        MultipartBody.Part audioPart = MultipartBody.Part.createFormData(
                "audio",
                "speaking_drill.wav",
                audioBody
        );

        Call<SpeakingDrillEvaluationResponseDto> call = apiService.evaluateSpeakingDrill(
                audioPart,
                exerciseIdBody,
                dimensionBody,
                targetsBody,
                minWordsBody
        );
        call.enqueue(new Callback<SpeakingDrillEvaluationResponseDto>() {
            @Override
            public void onResponse(
                    @NonNull Call<SpeakingDrillEvaluationResponseDto> call,
                    @NonNull Response<SpeakingDrillEvaluationResponseDto> response
            ) {
                if (call.isCanceled()) {
                    return;
                }
                SpeakingDrillEvaluationResponseDto body = response.body();
                if (response.isSuccessful()) {
                    if (body == null || isBlank(body.getExerciseId())) {
                        callback.onResult(AssessmentResult.error(
                                "Received an incomplete speaking evaluation from backend.",
                                response.code(),
                                AssessmentErrorKind.MALFORMED_RESPONSE
                        ));
                    } else {
                        callback.onResult(AssessmentResult.success(body, response.code()));
                    }
                    return;
                }
                callback.onResult(buildHttpErrorResult(response));
            }

            @Override
            public void onFailure(
                    @NonNull Call<SpeakingDrillEvaluationResponseDto> call,
                    @NonNull Throwable t
            ) {
                if (call.isCanceled()) {
                    return;
                }
                callback.onResult(AssessmentResult.error(
                        ApiErrorParser.parseThrowable(t),
                        0,
                        AssessmentErrorKind.NETWORK_ERROR
                ));
            }
        });
        return call::cancel;
    }

    @NonNull
    static <T> AssessmentResult<T> buildHttpErrorResult(@NonNull Response<?> response) {
        int code = response.code();
        String message = ApiErrorParser.parseHttpError(response);
        AssessmentErrorKind kind = classifyHttpError(code, message);
        return AssessmentResult.error(message, code, kind);
    }

    @NonNull
    static AssessmentErrorKind classifyHttpError(int code, @Nullable String message) {
        if (code == 401) {
            return AssessmentErrorKind.UNAUTHORIZED_401;
        }
        if (code == 403) {
            return AssessmentErrorKind.FORBIDDEN_403;
        }
        if (code == 404) {
            return AssessmentErrorKind.NOT_FOUND_404;
        }
        if (code == 422) {
            return AssessmentErrorKind.UNPROCESSABLE_422;
        }
        if (code == 409) {
            String lower = message != null ? message.toLowerCase(Locale.US) : "";
            if (lower.contains("max") && lower.contains("attempt")) {
                return AssessmentErrorKind.CONFLICT_MAX_ATTEMPTS_409;
            }
            if (lower.contains("in progress") || lower.contains("not ready")) {
                return AssessmentErrorKind.CONFLICT_NOT_READY_409;
            }
            if (lower.contains("failed")) {
                return AssessmentErrorKind.CONFLICT_FAILED_409;
            }
            return AssessmentErrorKind.CONFLICT_OTHER_409;
        }
        return AssessmentErrorKind.SERVER_OR_OTHER_ERROR;
    }

    private static boolean isBlank(@Nullable String value) {
        return value == null || value.trim().isEmpty();
    }
}
