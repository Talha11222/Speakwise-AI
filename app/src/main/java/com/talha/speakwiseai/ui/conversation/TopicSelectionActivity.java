package com.talha.speakwiseai.ui.conversation;

import android.content.Intent;
import android.os.Bundle;
import android.view.View;

import androidx.activity.EdgeToEdge;
import androidx.annotation.NonNull;
import androidx.annotation.Nullable;
import androidx.appcompat.app.AppCompatActivity;
import androidx.core.content.ContextCompat;
import androidx.core.graphics.Insets;
import androidx.core.view.ViewCompat;
import androidx.core.view.WindowInsetsCompat;
import androidx.lifecycle.ViewModelProvider;
import androidx.recyclerview.widget.LinearLayoutManager;

import com.talha.speakwiseai.R;
import com.talha.speakwiseai.data.model.ConversationTopic;
import com.talha.speakwiseai.data.model.StartedSessionResult;
import com.talha.speakwiseai.databinding.ActivityTopicSelectionBinding;
import com.talha.speakwiseai.ui.auth.LoginActivity;
import com.talha.speakwiseai.util.Resource;

import java.util.List;

/**
 * Screen displaying backend connectivity status, the Surprise Me option,
 * and curated English speaking topics retrieved from FastAPI `GET /api/v1/topics`.
 */
public class TopicSelectionActivity extends AppCompatActivity {

    private ActivityTopicSelectionBinding binding;
    private TopicSelectionViewModel viewModel;
    private TopicAdapter topicAdapter;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        EdgeToEdge.enable(this);
        binding = ActivityTopicSelectionBinding.inflate(getLayoutInflater());
        setContentView(binding.getRoot());

        ViewCompat.setOnApplyWindowInsetsListener(binding.topicSelectionRoot, (v, insets) -> {
            Insets systemBars = insets.getInsets(WindowInsetsCompat.Type.systemBars());
            v.setPadding(systemBars.left, systemBars.top, systemBars.right, systemBars.bottom);
            return insets;
        });

        viewModel = new ViewModelProvider(this).get(TopicSelectionViewModel.class);
        if (!viewModel.isUserSignedIn()) {
            redirectToLogin();
            return;
        }

        setupRecyclerView();
        setupListeners();
        observeViewModel();

        if (savedInstanceState == null) {
            viewModel.loadTopicsAndHealth();
        }
    }

    @Override
    protected void onStart() {
        super.onStart();
        if (!viewModel.isUserSignedIn()) {
            redirectToLogin();
        }
    }

    private void setupRecyclerView() {
        topicAdapter = new TopicAdapter(this::handleTopicSelected);
        binding.rvTopics.setLayoutManager(new LinearLayoutManager(this));
        binding.rvTopics.setAdapter(topicAdapter);
    }

    private void setupListeners() {
        binding.btnBackTopics.setOnClickListener(v -> finish());
        binding.btnRefreshTopics.setOnClickListener(v -> viewModel.loadTopicsAndHealth());
        binding.btnRetryTopics.setOnClickListener(v -> viewModel.loadTopicsAndHealth());
        binding.btnRetryStartSession.setOnClickListener(v -> viewModel.retryLastSessionStart());
        binding.btnDismissStartError.setOnClickListener(v -> viewModel.clearStartSessionState());
    }

    private void observeViewModel() {
        viewModel.getStartSessionState().observe(this, this::renderStartSessionState);

        viewModel.getBackendOnlineState().observe(this, isOnline -> {
            if (isOnline == null) {
                return;
            }
            if (isOnline) {
                binding.tvBackendStatus.setText(R.string.topics_status_online);
                binding.tvBackendStatus.setBackgroundResource(R.drawable.bg_pill_soft_blue);
                binding.tvBackendStatus.setTextColor(
                        ContextCompat.getColor(this, R.color.sw_on_primary_container)
                );
            } else {
                binding.tvBackendStatus.setText(R.string.topics_status_offline);
                binding.tvBackendStatus.setBackgroundResource(R.drawable.bg_error_banner);
                binding.tvBackendStatus.setTextColor(
                        ContextCompat.getColor(this, R.color.sw_on_error_container)
                );
            }
        });

        viewModel.getTopicsState().observe(this, resource -> {
            if (resource == null) {
                return;
            }

            if (resource.getStatus() == Resource.Status.LOADING) {
                binding.layoutTopicsLoading.setVisibility(View.VISIBLE);
                binding.cardTopicsError.setVisibility(View.GONE);
                binding.rvTopics.setVisibility(View.GONE);
                binding.btnRefreshTopics.setEnabled(false);
                binding.tvBackendStatus.setText(R.string.topics_status_checking);
                return;
            }

            binding.layoutTopicsLoading.setVisibility(View.GONE);
            binding.btnRefreshTopics.setEnabled(true);

            if (resource.getStatus() == Resource.Status.SUCCESS && resource.getData() != null) {
                List<ConversationTopic> topics = resource.getData();
                topicAdapter.submitTopics(topics);
                binding.cardTopicsError.setVisibility(View.GONE);
                binding.rvTopics.setVisibility(View.VISIBLE);
            } else if (resource.getStatus() == Resource.Status.ERROR) {
                binding.rvTopics.setVisibility(View.GONE);
                binding.cardTopicsError.setVisibility(View.VISIBLE);
                String message = resource.getMessage();
                binding.tvTopicsErrorMessage.setText(
                        message != null ? message : getString(R.string.topics_error_title)
                );
            }
        });
    }

    private void handleTopicSelected(@NonNull ConversationTopic topic) {
        viewModel.startSessionForTopic(topic);
    }

    private void renderStartSessionState(@Nullable Resource<StartedSessionResult> resource) {
        if (resource == null) {
            binding.cardSessionStarting.setVisibility(View.GONE);
            binding.cardSessionStartError.setVisibility(View.GONE);
            topicAdapter.setInteractionEnabled(true);
            binding.btnRefreshTopics.setEnabled(true);
            return;
        }

        switch (resource.getStatus()) {
            case LOADING: {
                ConversationTopic selected = viewModel.getLastSelectedTopic();
                String title = selected != null ? selected.getTitle() : "";
                binding.tvSessionStartingLabel.setText(
                        getString(R.string.session_starting_format, title)
                );
                binding.cardSessionStarting.setVisibility(View.VISIBLE);
                binding.cardSessionStartError.setVisibility(View.GONE);
                topicAdapter.setInteractionEnabled(false);
                binding.btnRefreshTopics.setEnabled(false);
                break;
            }
            case ERROR: {
                binding.cardSessionStarting.setVisibility(View.GONE);
                String message = resource.getMessage();
                binding.tvSessionStartErrorMessage.setText(
                        message != null ? message : getString(R.string.session_start_failed_title)
                );
                binding.cardSessionStartError.setVisibility(View.VISIBLE);
                topicAdapter.setInteractionEnabled(true);
                binding.btnRefreshTopics.setEnabled(true);
                break;
            }
            case SUCCESS: {
                StartedSessionResult result = resource.getData();
                // Consume the one-shot event so returning via Back does not re-navigate.
                viewModel.clearStartSessionState();
                if (result != null) {
                    startActivity(ConversationActivity.createIntent(this, result));
                }
                break;
            }
            default:
                break;
        }
    }

    private void redirectToLogin() {
        Intent intent = new Intent(this, LoginActivity.class);
        intent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK | Intent.FLAG_ACTIVITY_CLEAR_TASK);
        startActivity(intent);
        finish();
    }
}
