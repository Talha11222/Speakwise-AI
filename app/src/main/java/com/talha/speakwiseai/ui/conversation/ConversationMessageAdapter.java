package com.talha.speakwiseai.ui.conversation;

import android.view.LayoutInflater;
import android.view.ViewGroup;

import androidx.annotation.NonNull;
import androidx.recyclerview.widget.RecyclerView;

import com.talha.speakwiseai.R;
import com.talha.speakwiseai.data.model.ConversationMessage;
import com.talha.speakwiseai.databinding.ItemMessageAiBinding;
import com.talha.speakwiseai.databinding.ItemMessageUserBinding;

import java.text.DateFormat;
import java.util.ArrayList;
import java.util.Date;
import java.util.List;
import java.util.Locale;

/**
 * Renders AI (left) and learner (right) chat bubbles for a conversation session.
 */
public class ConversationMessageAdapter extends RecyclerView.Adapter<RecyclerView.ViewHolder> {

    static final int VIEW_TYPE_AI = 1;
    static final int VIEW_TYPE_USER = 2;

    private final List<ConversationMessage> messages = new ArrayList<>();

    public void submitMessages(@NonNull List<ConversationMessage> newMessages) {
        messages.clear();
        messages.addAll(newMessages);
        notifyDataSetChanged();
    }

    @Override
    public int getItemViewType(int position) {
        return messages.get(position).isAssistant() ? VIEW_TYPE_AI : VIEW_TYPE_USER;
    }

    @NonNull
    @Override
    public RecyclerView.ViewHolder onCreateViewHolder(@NonNull ViewGroup parent, int viewType) {
        LayoutInflater inflater = LayoutInflater.from(parent.getContext());
        if (viewType == VIEW_TYPE_AI) {
            return new AiViewHolder(ItemMessageAiBinding.inflate(inflater, parent, false));
        }
        return new UserViewHolder(ItemMessageUserBinding.inflate(inflater, parent, false));
    }

    @Override
    public void onBindViewHolder(@NonNull RecyclerView.ViewHolder holder, int position) {
        ConversationMessage message = messages.get(position);
        if (holder instanceof AiViewHolder) {
            ((AiViewHolder) holder).bind(message);
        } else if (holder instanceof UserViewHolder) {
            ((UserViewHolder) holder).bind(message);
        }
    }

    @Override
    public int getItemCount() {
        return messages.size();
    }

    @NonNull
    static String formatTime(long createdAtMs) {
        if (createdAtMs <= 0) {
            return "";
        }
        return DateFormat.getTimeInstance(DateFormat.SHORT).format(new Date(createdAtMs));
    }

    static class AiViewHolder extends RecyclerView.ViewHolder {
        private final ItemMessageAiBinding binding;

        AiViewHolder(@NonNull ItemMessageAiBinding binding) {
            super(binding.getRoot());
            this.binding = binding;
        }

        void bind(@NonNull ConversationMessage message) {
            binding.tvAiBubbleOverline.setText(
                    message.isOpeningQuestion()
                            ? R.string.conversation_ai_opening_overline
                            : R.string.conversation_ai_reply_overline
            );
            binding.tvAiBubbleText.setText(message.getText());
            binding.tvAiBubbleTimestamp.setText(formatTime(message.getCreatedAt()));
        }
    }

    static class UserViewHolder extends RecyclerView.ViewHolder {
        private final ItemMessageUserBinding binding;

        UserViewHolder(@NonNull ItemMessageUserBinding binding) {
            super(binding.getRoot());
            this.binding = binding;
        }

        void bind(@NonNull ConversationMessage message) {
            binding.tvUserBubbleOverline.setText(R.string.conversation_user_turn_overline);
            binding.tvUserBubbleText.setText(message.getText());
            String timeText = formatTime(message.getCreatedAt());
            if (message.getAudioDurationSec() > 0.0) {
                String durationText = String.format(Locale.US, "%.1fs", message.getAudioDurationSec());
                binding.tvUserBubbleMeta.setText(
                        timeText.isEmpty() ? durationText : durationText + " • " + timeText
                );
            } else {
                binding.tvUserBubbleMeta.setText(timeText);
            }
        }
    }
}
