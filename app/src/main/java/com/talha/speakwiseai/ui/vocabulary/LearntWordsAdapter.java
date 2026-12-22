package com.talha.speakwiseai.ui.vocabulary;

import android.view.LayoutInflater;
import android.view.View;
import android.view.ViewGroup;
import android.widget.TextView;

import androidx.annotation.NonNull;
import androidx.recyclerview.widget.RecyclerView;

import com.talha.speakwiseai.R;
import com.talha.speakwiseai.data.remote.api.dto.LearntWordDto;

import java.util.ArrayList;
import java.util.List;

/**
 * RecyclerView adapter displaying the user's acknowledged/learnt words newest-first.
 */
public class LearntWordsAdapter extends RecyclerView.Adapter<LearntWordsAdapter.ViewHolder> {

    private final List<LearntWordDto> items = new ArrayList<>();

    public void submitList(@NonNull List<LearntWordDto> words) {
        items.clear();
        items.addAll(words);
        notifyDataSetChanged();
    }

    @NonNull
    @Override
    public ViewHolder onCreateViewHolder(@NonNull ViewGroup parent, int viewType) {
        View view = LayoutInflater.from(parent.getContext())
                .inflate(R.layout.item_learnt_word, parent, false);
        return new ViewHolder(view);
    }

    @Override
    public void onBindViewHolder(@NonNull ViewHolder holder, int position) {
        LearntWordDto item = items.get(position);
        holder.tvWord.setText(item.getWord());

        String meta = WordOfFiveHoursFormatter.formatMeta(
                item.getPhonetic(),
                item.getPartOfSpeech()
        );
        if (!meta.isEmpty()) {
            holder.tvMeta.setText(meta);
            holder.tvMeta.setVisibility(View.VISIBLE);
        } else {
            holder.tvMeta.setVisibility(View.GONE);
        }

        holder.tvDefinition.setText(item.getDefinition());
        if (!item.getExample().isEmpty()) {
            holder.tvExample.setText("\"" + item.getExample() + "\"");
            holder.tvExample.setVisibility(View.VISIBLE);
        } else {
            holder.tvExample.setVisibility(View.GONE);
        }
    }

    @Override
    public int getItemCount() {
        return items.size();
    }

    static final class ViewHolder extends RecyclerView.ViewHolder {
        final TextView tvWord;
        final TextView tvMeta;
        final TextView tvDefinition;
        final TextView tvExample;

        ViewHolder(@NonNull View itemView) {
            super(itemView);
            tvWord = itemView.findViewById(R.id.tvLearntWordTitle);
            tvMeta = itemView.findViewById(R.id.tvLearntWordMeta);
            tvDefinition = itemView.findViewById(R.id.tvLearntWordDefinition);
            tvExample = itemView.findViewById(R.id.tvLearntWordExample);
        }
    }
}
