package com.talha.speakwiseai.ui.conversation;

import android.view.LayoutInflater;
import android.view.ViewGroup;

import androidx.annotation.NonNull;
import androidx.annotation.Nullable;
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
 * Renders AI (left, with Listen/Stop TTS control) and learner (right) chat bubbles.
 */
public class ConversationMessageAdapter extends RecyclerView.Adapter<RecyclerView.ViewHolder> {

    public interface OnAiSpeakClickListener {
        void onAiSpeakClicked(@NonNull ConversationMessage message);
    }

    static final int VIEW_TYPE_AI = 1;
    static final int VIEW_TYPE_USER = 2;

    private final List<ConversationMessage> messages = new ArrayList<>();
    @Nullable
    private final OnAiSpeakClickListener speakClickListener;
    @Nullable
    private String speakingMessageId;

    public ConversationMessageAdapter() {
        this(null);
    }

    public ConversationMessageAdapter(@Nullable OnAiSpeakClickListener speakClickListener) {
        this.speakClickListener = speakClickListener;
    }

    public void submitMessages(@NonNull List<ConversationMessage> newMessages) {
        messages.clear();
        messages.addAll(newMessages);
        notifyDataSetChanged();
    }

    public void setSpeakingMessageId(@Nullable String activeMessageId) {
        String previous = this.speakingMessageId;
        if ((previous == null && activeMessageId == null)
                || (previous != null && previous.equals(activeMessageId))) {
            return;
        }
        this.speakingMessageId = activeMessageId;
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
            boolean isCurrentlySpeaking = speakingMessageId != null
                    && speakingMessageId.equals(message.getMessageId());
            ((AiViewHolder) holder).bind(message, isCurrentlySpeaking, speakClickListener);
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

        void bind(
                @NonNull ConversationMessage message,
                boolean isCurrentlySpeaking,
                @Nullable OnAiSpeakClickListener listener
        ) {
            binding.tvAiBubbleOverline.setText(
                    message.isOpeningQuestion()
                            ? R.string.conversation_ai_opening_overline
                            : R.string.conversation_ai_reply_overline
            );
            binding.tvAiBubbleText.setText(message.getText());
            binding.tvAiBubbleTimestamp.setText(formatTime(message.getCreatedAt()));
            binding.btnAiBubbleSpeak.setText(
                    isCurrentlySpeaking ? R.string.btn_stop_speaking : R.string.btn_listen_ai
            );
            binding.btnAiBubbleSpeak.setOnClickListener(v -> {
                if (listener != null) {
                    listener.onAiSpeakClicked(message);
                }
            });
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
