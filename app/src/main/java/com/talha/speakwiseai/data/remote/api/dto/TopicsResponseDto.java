package com.talha.speakwiseai.data.remote.api.dto;

import androidx.annotation.Nullable;

import com.google.gson.annotations.SerializedName;

import java.util.List;

/**
 * DTO matching FastAPI's `GET /api/v1/topics` response payload.
 */
public class TopicsResponseDto {

    @SerializedName("topics")
    private List<TopicDto> topics;

    @SerializedName("supports_surprise_topic")
    private boolean supportsSurpriseTopic = true;

    @Nullable
    public List<TopicDto> getTopics() {
        return topics;
    }

    public boolean isSupportsSurpriseTopic() {
        return supportsSurpriseTopic;
    }
}
