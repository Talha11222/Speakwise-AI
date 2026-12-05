package com.talha.speakwiseai.ui.conversation;

import android.content.Context;
import android.util.TypedValue;
import android.view.LayoutInflater;
import android.view.View;
import android.view.ViewGroup;

import androidx.annotation.NonNull;
import androidx.core.content.ContextCompat;
import androidx.recyclerview.widget.RecyclerView;

import com.talha.speakwiseai.R;
import com.talha.speakwiseai.data.model.ConversationTopic;
import com.talha.speakwiseai.data.model.LearningTier;
import com.talha.speakwiseai.databinding.ItemConversationTopicBinding;

import java.util.ArrayList;
import java.util.List;

/**
 * RecyclerView Adapter rendering the AI-tailored Surprise Me card and curated speaking topics.
 */
public class TopicAdapter extends RecyclerView.Adapter<TopicAdapter.TopicViewHolder> {

    public interface OnTopicClickListener {
        void onTopicSelected(@NonNull ConversationTopic topic);
    }

    private final List<ConversationTopic> items = new ArrayList<>();
    private final OnTopicClickListener listener;
    private boolean interactionEnabled = true;

    public TopicAdapter(@NonNull OnTopicClickListener listener) {
        this.listener = listener;
    }

    public void setInteractionEnabled(boolean enabled) {
        if (this.interactionEnabled != enabled) {
            this.interactionEnabled = enabled;
            notifyDataSetChanged();
        }
    }

    public void submitTopics(@NonNull List<ConversationTopic> newTopics) {
        items.clear();
        items.addAll(newTopics);
        notifyDataSetChanged();
    }

    @NonNull
    @Override
    public TopicViewHolder onCreateViewHolder(@NonNull ViewGroup parent, int viewType) {
        ItemConversationTopicBinding binding = ItemConversationTopicBinding.inflate(
                LayoutInflater.from(parent.getContext()),
                parent,
                false
        );
        return new TopicViewHolder(binding);
    }

    @Override
    public void onBindViewHolder(@NonNull TopicViewHolder holder, int position) {
        holder.bind(items.get(position), listener, interactionEnabled);
    }

    @Override
    public int getItemCount() {
        return items.size();
    }

    static final class TopicViewHolder extends RecyclerView.ViewHolder {

        private final ItemConversationTopicBinding binding;

        TopicViewHolder(@NonNull ItemConversationTopicBinding binding) {
            super(binding.getRoot());
            this.binding = binding;
        }

        void bind(
                @NonNull ConversationTopic topic,
                @NonNull OnTopicClickListener clickListener,
                boolean isEnabled
        ) {
            Context context = binding.getRoot().getContext();
            binding.tvTopicTitle.setText(topic.getTitle());
            binding.tvTopicDescription.setText(topic.getDescription());

            if (topic.isSurpriseTopic()) {
                binding.cardTopicItem.setCardBackgroundColor(
                        ContextCompat.getColor(context, R.color.sw_surface_lavender)
                );
                binding.cardTopicItem.setStrokeColor(
                        ContextCompat.getColor(context, R.color.sw_border_lavender)
                );
                binding.cardTopicItem.setStrokeWidth(dpToPx(context, 1.5f));

                binding.tvTopicCategoryPill.setText(R.string.topic_surprise_badge);
                binding.tvTopicCategoryPill.setBackgroundResource(R.drawable.bg_pill_lavender);
                binding.tvTopicCategoryPill.setTextColor(
                        ContextCompat.getColor(context, R.color.sw_accent_lavender_text)
                );
                binding.tvTopicRecommendedTiers.setVisibility(View.GONE);
            } else {
                binding.cardTopicItem.setCardBackgroundColor(
                        ContextCompat.getColor(context, R.color.sw_surface)
                );
                binding.cardTopicItem.setStrokeColor(
                        ContextCompat.getColor(context, R.color.sw_border_subtle)
                );
                binding.cardTopicItem.setStrokeWidth(dpToPx(context, 1.0f));

                binding.tvTopicCategoryPill.setText(topic.getCategory());
                binding.tvTopicCategoryPill.setBackgroundResource(R.drawable.bg_pill_soft_blue);
                binding.tvTopicCategoryPill.setTextColor(
                        ContextCompat.getColor(context, R.color.sw_on_primary_container)
                );

                String formattedTiers = formatTierNames(topic.getRecommendedTiers());
                if (!formattedTiers.isEmpty()) {
                    binding.tvTopicRecommendedTiers.setText(
                            context.getString(R.string.topic_recommended_tiers_format, formattedTiers)
                    );
                    binding.tvTopicRecommendedTiers.setVisibility(View.VISIBLE);
                } else {
                    binding.tvTopicRecommendedTiers.setVisibility(View.GONE);
                }
            }

            binding.cardTopicItem.setEnabled(isEnabled);
            binding.cardTopicItem.setAlpha(isEnabled ? 1.0f : 0.6f);
            binding.cardTopicItem.setOnClickListener(v -> {
                if (isEnabled) {
                    clickListener.onTopicSelected(topic);
                }
            });
        }

        @NonNull
        private static String formatTierNames(@NonNull List<String> rawTiers) {
            if (rawTiers.isEmpty()) {
                return "";
            }
            StringBuilder sb = new StringBuilder();
            for (int i = 0; i < rawTiers.size(); i++) {
                String raw = rawTiers.get(i);
                if (raw == null || raw.trim().isEmpty()) {
                    continue;
                }
                if (sb.length() > 0) {
                    sb.append(", ");
                }
                sb.append(LearningTier.fromString(raw).getDisplayName());
            }
            return sb.toString();
        }

        private static int dpToPx(@NonNull Context context, float dp) {
            return Math.round(TypedValue.applyDimension(
                    TypedValue.COMPLEX_UNIT_DIP,
                    dp,
                    context.getResources().getDisplayMetrics()
            ));
        }
    }
}
