package com.talha.speakwiseai.data.model;

import androidx.annotation.NonNull;

import java.util.Collections;
import java.util.List;

/**
 * Domain model representing a speaking practice topic retrieved from the FastAPI backend.
 */
public class ConversationTopic {

    public static final String SURPRISE_TOPIC_ID = "surprise_ai";

    @NonNull
    private final String topicId;
    @NonNull
    private final String title;
    @NonNull
    private final String category;
    @NonNull
    private final String description;
    @NonNull
    private final List<String> recommendedTiers;
    private final boolean surpriseTopic;

    public ConversationTopic(
            @NonNull String topicId,
            @NonNull String title,
            @NonNull String category,
            @NonNull String description,
            @NonNull List<String> recommendedTiers,
            boolean surpriseTopic
    ) {
        this.topicId = topicId;
        this.title = title;
        this.category = category;
        this.description = description;
        this.recommendedTiers = Collections.unmodifiableList(recommendedTiers);
        this.surpriseTopic = surpriseTopic;
    }

    @NonNull
    public static ConversationTopic createSurpriseTopic() {
        return new ConversationTopic(
                SURPRISE_TOPIC_ID,
                "Surprise Me",
                "AI Tailored Selection",
                "Let SpeakWise AI choose an engaging conversation topic matched to your current Learning Tier.",
                Collections.emptyList(),
                true
        );
    }

    @NonNull
    public String getTopicId() {
        return topicId;
    }

    @NonNull
    public String getTitle() {
        return title;
    }

    @NonNull
    public String getCategory() {
        return category;
    }

    @NonNull
    public String getDescription() {
        return description;
    }

    @NonNull
    public List<String> getRecommendedTiers() {
        return recommendedTiers;
    }

    public boolean isSurpriseTopic() {
        return surpriseTopic;
    }
}
