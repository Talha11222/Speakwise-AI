package com.talha.speakwiseai.ui.conversation;

import androidx.annotation.NonNull;
import androidx.annotation.Nullable;
import androidx.lifecycle.LiveData;
import androidx.lifecycle.MutableLiveData;
import androidx.lifecycle.ViewModel;

import com.talha.speakwiseai.data.model.ConversationTopic;
import com.talha.speakwiseai.data.model.StartedSessionResult;
import com.talha.speakwiseai.data.repository.AuthRepository;
import com.talha.speakwiseai.data.repository.ConversationRepository;
import com.talha.speakwiseai.util.Resource;

import java.util.List;

/**
 * ViewModel managing backend health connectivity, speaking topic loading,
 * and authenticated session creation (`POST /api/v1/conversation/session/start`).
 */
public class TopicSelectionViewModel extends ViewModel {

    private final AuthRepository authRepository;
    private final ConversationRepository conversationRepository;

    private final MutableLiveData<Boolean> backendOnlineState = new MutableLiveData<>();
    private final MutableLiveData<Resource<List<ConversationTopic>>> topicsState =
            new MutableLiveData<>();
    private final MutableLiveData<Resource<StartedSessionResult>> startSessionState =
            new MutableLiveData<>();

    @Nullable
    private ConversationTopic lastSelectedTopic;

    public TopicSelectionViewModel() {
        this(new AuthRepository(), new ConversationRepository());
    }

    public TopicSelectionViewModel(
            @NonNull AuthRepository authRepository,
            @NonNull ConversationRepository conversationRepository
    ) {
        this.authRepository = authRepository;
        this.conversationRepository = conversationRepository;
    }

    public boolean isUserSignedIn() {
        return authRepository.isUserSignedIn();
    }

    public LiveData<Boolean> getBackendOnlineState() {
        return backendOnlineState;
    }

    public LiveData<Resource<List<ConversationTopic>>> getTopicsState() {
        return topicsState;
    }

    public LiveData<Resource<StartedSessionResult>> getStartSessionState() {
        return startSessionState;
    }

    @Nullable
    public ConversationTopic getLastSelectedTopic() {
        return lastSelectedTopic;
    }

    public void loadTopicsAndHealth() {
        topicsState.setValue(Resource.loading());

        conversationRepository.checkBackendHealth(
                (isOnline, statusMessage) -> backendOnlineState.postValue(isOnline)
        );

        conversationRepository.getConversationTopics(new ConversationRepository.TopicsCallback() {
            @Override
            public void onSuccess(@NonNull List<ConversationTopic> topics) {
                backendOnlineState.postValue(true);
                topicsState.postValue(Resource.success(topics));
            }

            @Override
            public void onError(@NonNull String errorMessage) {
                topicsState.postValue(Resource.error(errorMessage, null));
            }
        });
    }

    public void startSessionForTopic(@NonNull ConversationTopic topic) {
        Resource<StartedSessionResult> current = startSessionState.getValue();
        if (current != null && current.getStatus() == Resource.Status.LOADING) {
            return;
        }

        this.lastSelectedTopic = topic;
        startSessionState.setValue(Resource.loading());

        conversationRepository.startSession(
                topic.getTopicId(),
                null,
                new ConversationRepository.StartSessionCallback() {
                    @Override
                    public void onSuccess(@NonNull StartedSessionResult result) {
                        backendOnlineState.postValue(true);
                        startSessionState.postValue(Resource.success(result));
                    }

                    @Override
                    public void onError(@NonNull String errorMessage) {
                        startSessionState.postValue(Resource.error(errorMessage, null));
                    }
                }
        );
    }

    public void retryLastSessionStart() {
        if (lastSelectedTopic != null) {
            startSessionForTopic(lastSelectedTopic);
        }
    }

    public void clearStartSessionState() {
        startSessionState.setValue(null);
    }
}
