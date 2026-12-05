package com.talha.speakwiseai.data.remote.api.dto;

import androidx.annotation.Nullable;

import com.google.gson.annotations.SerializedName;

import java.util.List;

/**
 * DTO matching a topic item returned by FastAPI `GET /api/v1/topics`.
 */
public class TopicDto {

    @SerializedName("topic_id")
    private String topicId;

    @SerializedName("title")
    private String title;

    @SerializedName("category")
    private String category;

    @SerializedName("description")
    private String description;

    @SerializedName("recommended_tiers")
    private List<String> recommendedTiers;

    @Nullable
    public String getTopicId() {
        return topicId;
    }

    @Nullable
    public String getTitle() {
        return title;
    }

    @Nullable
    public String getCategory() {
        return category;
    }

    @Nullable
    public String getDescription() {
        return description;
    }

    @Nullable
    public List<String> getRecommendedTiers() {
        return recommendedTiers;
    }
}
