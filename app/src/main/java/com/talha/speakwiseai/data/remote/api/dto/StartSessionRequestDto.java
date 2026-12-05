package com.talha.speakwiseai.data.remote.api.dto;

import androidx.annotation.NonNull;
import androidx.annotation.Nullable;

import com.google.gson.annotations.SerializedName;

/**
 * Request body DTO for `POST /api/v1/conversation/session/start`.
 * Never includes a client-supplied UID; backend derives UID strictly from the verified token.
 */
public class StartSessionRequestDto {

    @SerializedName("topic_id")
    private final String topicId;

    @SerializedName("custom_topic")
    private final String customTopic;

    public StartSessionRequestDto(@NonNull String topicId, @Nullable String customTopic) {
        this.topicId = topicId;
        this.customTopic = customTopic;
    }

    @NonNull
    public String getTopicId() {
        return topicId;
    }

    @Nullable
    public String getCustomTopic() {
        return customTopic;
    }
}
