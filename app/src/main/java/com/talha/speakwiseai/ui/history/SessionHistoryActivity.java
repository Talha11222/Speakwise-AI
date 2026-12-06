package com.talha.speakwiseai.ui.history;

import android.content.Intent;
import android.os.Bundle;
import android.view.View;

import androidx.activity.EdgeToEdge;
import androidx.annotation.NonNull;
import androidx.appcompat.app.AppCompatActivity;
import androidx.core.graphics.Insets;
import androidx.core.view.ViewCompat;
import androidx.core.view.WindowInsetsCompat;
import androidx.lifecycle.ViewModelProvider;
import androidx.recyclerview.widget.LinearLayoutManager;

import com.talha.speakwiseai.R;
import com.talha.speakwiseai.data.model.ConversationSession;
import com.talha.speakwiseai.databinding.ActivitySessionHistoryBinding;
import com.talha.speakwiseai.ui.auth.LoginActivity;
import com.talha.speakwiseai.ui.conversation.ConversationActivity;
import com.talha.speakwiseai.ui.conversation.TopicSelectionActivity;

/**
 * Displays the signed-in user's speaking session history loaded read-only from Cloud Firestore
 * (`users/{uid}/sessions`, ordered by `updatedAt` descending) with pagination, refresh,
 * completed-session viewing, and active-session resumption.
 */
public class SessionHistoryActivity extends AppCompatActivity {

    private ActivitySessionHistoryBinding binding;
    private SessionHistoryViewModel viewModel;
    private SessionHistoryAdapter adapter;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        EdgeToEdge.enable(this);
        binding = ActivitySessionHistoryBinding.inflate(getLayoutInflater());
        setContentView(binding.getRoot());

        ViewCompat.setOnApplyWindowInsetsListener(binding.sessionHistoryRoot, (v, insets) -> {
            Insets systemBars = insets.getInsets(WindowInsetsCompat.Type.systemBars());
            v.setPadding(systemBars.left, systemBars.top, systemBars.right, systemBars.bottom);
            return insets;
        });

        viewModel = new ViewModelProvider(this).get(SessionHistoryViewModel.class);
        if (!viewModel.isUserSignedIn()) {
            redirectToLogin();
            return;
        }

        setupRecyclerView();
        setupListeners();
        observeViewModel();

        if (savedInstanceState == null) {
            viewModel.loadInitialSessions();
        }
    }

    @Override
    protected void onStart() {
        super.onStart();
        if (viewModel != null && !viewModel.isUserSignedIn()) {
            redirectToLogin();
        }
    }

    @Override
    protected void onResume() {
        super.onResume();
        if (viewModel != null && viewModel.isUserSignedIn()) {
            viewModel.refreshIfInitialized();
        }
    }

    private void setupRecyclerView() {
        adapter = new SessionHistoryAdapter(this::handleSessionClicked);
        binding.rvSessionHistory.setLayoutManager(new LinearLayoutManager(this));
        binding.rvSessionHistory.setAdapter(adapter);
    }

    private void setupListeners() {
        binding.btnBackHistory.setOnClickListener(v -> finish());
        binding.btnRefreshHistory.setOnClickListener(v -> viewModel.refreshSessions());
        binding.btnRetryHistory.setOnClickListener(v -> viewModel.refreshSessions());
        binding.btnLoadMoreSessions.setOnClickListener(v -> viewModel.loadMoreSessions());
        binding.btnStartPracticeFromEmpty.setOnClickListener(v -> {
            startActivity(new Intent(this, TopicSelectionActivity.class));
        });
    }

    private void observeViewModel() {
        viewModel.getSessionsState().observe(this, sessions -> {
            if (sessions != null) {
                adapter.submitSessions(sessions);
            }
        });

        viewModel.getUiModeState().observe(this, this::renderUiMode);

        viewModel.getRefreshingState().observe(this, isRefreshing -> updateHeaderBusyBar());
        viewModel.getOpeningSessionState().observe(this, isOpening -> {
            boolean opening = Boolean.TRUE.equals(isOpening);
            if (adapter != null) {
                adapter.setInteractionEnabled(!opening);
            }
            updateHeaderBusyBar();
        });

        viewModel.getOpenedSessionEvent().observe(this, loadedSession -> {
            if (loadedSession == null) {
                return;
            }
            viewModel.consumeOpenedSessionEvent();
            startActivity(ConversationActivity.createExistingSessionIntent(this, loadedSession));
        });

        viewModel.getLoadingMoreState().observe(this, isLoadingMore -> updateLoadMoreFooter());
        viewModel.getHasMoreState().observe(this, hasMore -> updateLoadMoreFooter());

        viewModel.getErrorMessageState().observe(this, errorMessage -> {
            if (errorMessage != null && !errorMessage.trim().isEmpty()) {
                binding.tvHistoryErrorMessage.setText(errorMessage);
                binding.cardHistoryError.setVisibility(View.VISIBLE);
            } else {
                binding.cardHistoryError.setVisibility(View.GONE);
            }
        });
    }

    private void renderUiMode(SessionHistoryViewModel.UiMode mode) {
        if (mode == null) {
            mode = SessionHistoryViewModel.UiMode.INITIAL_LOADING;
        }
        binding.layoutHistoryInitialLoading.setVisibility(
                mode == SessionHistoryViewModel.UiMode.INITIAL_LOADING ? View.VISIBLE : View.GONE
        );
        binding.layoutHistoryEmpty.setVisibility(
                mode == SessionHistoryViewModel.UiMode.EMPTY ? View.VISIBLE : View.GONE
        );
        binding.rvSessionHistory.setVisibility(
                mode == SessionHistoryViewModel.UiMode.CONTENT ? View.VISIBLE : View.GONE
        );
        updateLoadMoreFooter();
    }

    private void updateLoadMoreFooter() {
        boolean isContent = viewModel.getUiModeState().getValue() == SessionHistoryViewModel.UiMode.CONTENT;
        boolean hasMore = Boolean.TRUE.equals(viewModel.getHasMoreState().getValue());
        boolean loadingMore = Boolean.TRUE.equals(viewModel.getLoadingMoreState().getValue());

        if (!isContent || (!hasMore && !loadingMore)) {
            binding.layoutLoadMoreFooter.setVisibility(View.GONE);
            return;
        }
        binding.layoutLoadMoreFooter.setVisibility(View.VISIBLE);
        binding.progressLoadMoreSessions.setVisibility(loadingMore ? View.VISIBLE : View.GONE);
        binding.btnLoadMoreSessions.setVisibility(loadingMore ? View.GONE : View.VISIBLE);
        binding.btnLoadMoreSessions.setEnabled(!loadingMore);
    }

    private void updateHeaderBusyBar() {
        boolean refreshing = Boolean.TRUE.equals(viewModel.getRefreshingState().getValue());
        boolean opening = Boolean.TRUE.equals(viewModel.getOpeningSessionState().getValue());
        boolean busy = refreshing || opening;
        binding.progressHistoryRefreshing.setVisibility(busy ? View.VISIBLE : View.GONE);
        binding.btnRefreshHistory.setEnabled(!busy);
    }

    private void handleSessionClicked(@NonNull ConversationSession session) {
        viewModel.openSession(session);
    }

    private void redirectToLogin() {
        Intent intent = new Intent(this, LoginActivity.class);
        intent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK | Intent.FLAG_ACTIVITY_CLEAR_TASK);
        startActivity(intent);
        finish();
    }
}
