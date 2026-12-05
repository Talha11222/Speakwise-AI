package com.talha.speakwiseai.ui.conversation;

import android.content.Intent;
import android.os.Build;
import android.os.Bundle;

import androidx.activity.EdgeToEdge;
import androidx.annotation.NonNull;
import androidx.annotation.Nullable;
import androidx.appcompat.app.AppCompatActivity;
import androidx.core.graphics.Insets;
import androidx.core.view.ViewCompat;
import androidx.core.view.WindowInsetsCompat;
import androidx.lifecycle.ViewModelProvider;
import androidx.recyclerview.widget.LinearLayoutManager;

import com.talha.speakwiseai.R;
import com.talha.speakwiseai.data.model.ConversationSession;
import com.talha.speakwiseai.data.model.StartedSessionResult;
import com.talha.speakwiseai.databinding.ActivityConversationBinding;
import com.talha.speakwiseai.ui.auth.LoginActivity;

import java.io.Serializable;

/**
 * Conversation screen opened only after the backend has created a session (201 Created).
 * Checkpoint 2B.2: shows the session header and Gemini's opening question.
 */
public class ConversationActivity extends AppCompatActivity {

    public static final String EXTRA_STARTED_SESSION = "extra_started_session";

    private ActivityConversationBinding binding;
    private ConversationViewModel viewModel;
    private ConversationMessageAdapter messageAdapter;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);

        viewModel = new ViewModelProvider(this).get(ConversationViewModel.class);
        if (!viewModel.isUserSignedIn()) {
            redirectToLogin();
            return;
        }

        StartedSessionResult started = readStartedSession(getIntent());
        if (started == null && !viewModel.isInitialized()) {
            // Never render an empty conversation screen.
            finish();
            return;
        }
        if (started != null) {
            viewModel.initializeFromStartedSession(started);
        }

        EdgeToEdge.enable(this);
        binding = ActivityConversationBinding.inflate(getLayoutInflater());
        setContentView(binding.getRoot());

        ViewCompat.setOnApplyWindowInsetsListener(binding.conversationRoot, (v, insets) -> {
            Insets systemBars = insets.getInsets(WindowInsetsCompat.Type.systemBars());
            v.setPadding(systemBars.left, systemBars.top, systemBars.right, systemBars.bottom);
            return insets;
        });

        messageAdapter = new ConversationMessageAdapter();
        LinearLayoutManager layoutManager = new LinearLayoutManager(this);
        layoutManager.setStackFromEnd(true);
        binding.rvConversationMessages.setLayoutManager(layoutManager);
        binding.rvConversationMessages.setAdapter(messageAdapter);

        binding.btnBackConversation.setOnClickListener(v -> finish());
        binding.tvDockStatusTitle.setText(R.string.conversation_dock_ready_title);
        binding.tvDockStatusSubtitle.setText(R.string.conversation_dock_ready_subtitle);

        observeViewModel();
    }

    @Override
    protected void onStart() {
        super.onStart();
        if (viewModel != null && !viewModel.isUserSignedIn()) {
            redirectToLogin();
        }
    }

    private void observeViewModel() {
        viewModel.getSessionState().observe(this, this::bindSessionHeader);
        viewModel.getMessagesState().observe(this, messages -> {
            if (messages == null) {
                return;
            }
            messageAdapter.submitMessages(messages);
            if (!messages.isEmpty()) {
                binding.rvConversationMessages.scrollToPosition(messages.size() - 1);
            }
        });
    }

    private void bindSessionHeader(@Nullable ConversationSession session) {
        if (session == null) {
            return;
        }
        binding.tvSessionCategoryPill.setText(session.getTopicCategory());
        binding.tvSessionTopicTitle.setText(session.getTopicTitle());
        binding.tvSessionTierBadge.setText(getString(
                R.string.conversation_tier_badge_format,
                session.getLearningTier().getDisplayName()
        ));
        binding.tvSessionTurnPill.setText(session.getTurnCount() == 0
                ? getString(R.string.conversation_turn_count_zero)
                : getString(R.string.conversation_turn_count_format, session.getTurnCount()));
        binding.tvSessionStatusLabel.setText(R.string.conversation_active_badge);
    }

    @Nullable
    @SuppressWarnings("deprecation")
    private static StartedSessionResult readStartedSession(@Nullable Intent intent) {
        if (intent == null) {
            return null;
        }
        Serializable extra;
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            extra = intent.getSerializableExtra(EXTRA_STARTED_SESSION, StartedSessionResult.class);
        } else {
            extra = intent.getSerializableExtra(EXTRA_STARTED_SESSION);
        }
        return extra instanceof StartedSessionResult ? (StartedSessionResult) extra : null;
    }

    private void redirectToLogin() {
        Intent intent = new Intent(this, LoginActivity.class);
        intent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK | Intent.FLAG_ACTIVITY_CLEAR_TASK);
        startActivity(intent);
        finish();
    }

    @NonNull
    static Intent createIntent(@NonNull android.content.Context context,
                               @NonNull StartedSessionResult result) {
        return new Intent(context, ConversationActivity.class)
                .putExtra(EXTRA_STARTED_SESSION, result);
    }
}
