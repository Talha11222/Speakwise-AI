package com.talha.speakwiseai.ui.history;

import android.content.Context;
import android.view.LayoutInflater;
import android.view.View;
import android.view.ViewGroup;

import androidx.annotation.NonNull;
import androidx.annotation.Nullable;
import androidx.core.content.ContextCompat;
import androidx.recyclerview.widget.RecyclerView;

import com.talha.speakwiseai.R;
import com.talha.speakwiseai.data.model.ConversationSession;
import com.talha.speakwiseai.databinding.ItemSessionHistoryBinding;

import java.text.DateFormat;
import java.util.ArrayList;
import java.util.Date;
import java.util.List;
import java.util.Locale;

/**
 * RecyclerView adapter displaying the learner's speaking session history cards.
 */
public class SessionHistoryAdapter extends RecyclerView.Adapter<SessionHistoryAdapter.SessionViewHolder> {

    public interface OnSessionClickListener {
        void onSessionClicked(@NonNull ConversationSession session);
    }

    private final List<ConversationSession> sessions = new ArrayList<>();
    @Nullable
    private final OnSessionClickListener clickListener;
    private boolean interactionEnabled = true;

    public SessionHistoryAdapter(@Nullable OnSessionClickListener clickListener) {
        this.clickListener = clickListener;
    }

    public void submitSessions(@NonNull List<ConversationSession> newSessions) {
        sessions.clear();
        sessions.addAll(newSessions);
        notifyDataSetChanged();
    }

    public void setInteractionEnabled(boolean enabled) {
        if (this.interactionEnabled == enabled) {
            return;
        }
        this.interactionEnabled = enabled;
        notifyDataSetChanged();
    }

    @NonNull
    @Override
    public SessionViewHolder onCreateViewHolder(@NonNull ViewGroup parent, int viewType) {
        LayoutInflater inflater = LayoutInflater.from(parent.getContext());
        return new SessionViewHolder(ItemSessionHistoryBinding.inflate(inflater, parent, false));
    }

    @Override
    public void onBindViewHolder(@NonNull SessionViewHolder holder, int position) {
        holder.bind(sessions.get(position), interactionEnabled, clickListener);
    }

    @Override
    public int getItemCount() {
        return sessions.size();
    }

    /**
     * Selects the most meaningful timestamp to display for a session:
     * {@code endedAt} for completed sessions (if present), otherwise {@code updatedAt},
     * falling back to {@code startedAt}.
     */
    public static long selectDisplayTimestamp(@NonNull ConversationSession session) {
        if (!session.isActive() && session.getEndedAt() > 0L) {
            return session.getEndedAt();
        }
        if (session.getUpdatedAt() > 0L) {
            return session.getUpdatedAt();
        }
        return Math.max(0L, session.getStartedAt());
    }

    /**
     * Formats an epoch-millisecond timestamp into a concise date/time string.
     */
    @NonNull
    public static String formatTimestamp(long epochMs, @NonNull Locale locale) {
        if (epochMs <= 0L) {
            return "";
        }
        DateFormat fmt = DateFormat.getDateTimeInstance(DateFormat.MEDIUM, DateFormat.SHORT, locale);
        return fmt.format(new Date(epochMs));
    }

    static class SessionViewHolder extends RecyclerView.ViewHolder {
        private final ItemSessionHistoryBinding binding;

        SessionViewHolder(@NonNull ItemSessionHistoryBinding binding) {
            super(binding.getRoot());
            this.binding = binding;
        }

        void bind(
                @NonNull ConversationSession session,
                boolean interactionEnabled,
                @Nullable OnSessionClickListener listener
        ) {
            Context ctx = binding.getRoot().getContext();
            binding.getRoot().setEnabled(interactionEnabled);
            binding.getRoot().setAlpha(interactionEnabled ? 1.0f : 0.65f);
            binding.tvHistoryCategory.setText(session.getTopicCategory());
            binding.tvHistoryTopicTitle.setText(session.getTopicTitle());

            if (session.isActive()) {
                binding.tvHistoryStatus.setText(R.string.history_status_active);
                binding.tvHistoryStatus.setBackgroundResource(R.drawable.bg_pill_soft_blue);
                binding.tvHistoryStatus.setTextColor(
                        ContextCompat.getColor(ctx, R.color.sw_on_primary_container)
                );
            } else {
                binding.tvHistoryStatus.setText(R.string.history_status_completed);
                binding.tvHistoryStatus.setBackgroundResource(R.drawable.bg_pill_lavender);
                binding.tvHistoryStatus.setTextColor(
                        ContextCompat.getColor(ctx, R.color.sw_accent_lavender_text)
                );
            }

            String preview = session.getLastMessagePreview();
            if (preview.isEmpty()) {
                binding.tvHistoryPreview.setVisibility(View.GONE);
            } else {
                binding.tvHistoryPreview.setVisibility(View.VISIBLE);
                binding.tvHistoryPreview.setText(preview);
            }

            int turns = session.getTurnCount();
            if (turns == 0) {
                binding.tvHistoryTurnCount.setText(R.string.history_turn_count_zero);
            } else if (turns == 1) {
                binding.tvHistoryTurnCount.setText(R.string.history_turn_count_one);
            } else {
                binding.tvHistoryTurnCount.setText(
                        ctx.getString(R.string.history_turn_count_many, turns)
                );
            }

            long displayMs = selectDisplayTimestamp(session);
            String formattedDate = formatTimestamp(displayMs, Locale.getDefault());
            binding.tvHistoryDate.setText(
                    formattedDate.isEmpty()
                            ? ctx.getString(R.string.history_date_unknown)
                            : formattedDate
            );

            binding.getRoot().setOnClickListener(v -> {
                if (interactionEnabled && listener != null) {
                    listener.onSessionClicked(session);
                }
            });
        }
    }
}
