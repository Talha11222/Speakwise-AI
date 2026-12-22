package com.talha.speakwiseai.ui.auth;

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

import com.talha.speakwiseai.MainActivity;
import com.talha.speakwiseai.databinding.ActivityLoginBinding;
import com.talha.speakwiseai.ui.profile.ProfileSetupActivity;
import com.talha.speakwiseai.util.Resource;

/**
 * Entry-point Activity handling user sign-in and startup session routing.
 */
public class LoginActivity extends AppCompatActivity {

    private ActivityLoginBinding binding;
    private AuthViewModel authViewModel;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        EdgeToEdge.enable(this);
        binding = ActivityLoginBinding.inflate(getLayoutInflater());
        setContentView(binding.getRoot());

        ViewCompat.setOnApplyWindowInsetsListener(binding.loginRoot, (v, insets) -> {
            Insets bars = insets.getInsets(
                    WindowInsetsCompat.Type.systemBars() | WindowInsetsCompat.Type.ime()
            );
            v.setPadding(bars.left, bars.top, bars.right, bars.bottom);
            return insets;
        });

        authViewModel = new ViewModelProvider(this).get(AuthViewModel.class);

        setupListeners();
        observeViewModel();

        if (savedInstanceState == null && authViewModel.isUserSignedIn()) {
            authViewModel.verifyExistingSession();
        }
    }

    private void setupListeners() {
        binding.btnLogin.setOnClickListener(v -> {
            clearFieldErrors();
            String email = binding.etEmail.getText() != null
                    ? binding.etEmail.getText().toString()
                    : "";
            String password = binding.etPassword.getText() != null
                    ? binding.etPassword.getText().toString()
                    : "";
            authViewModel.login(email, password);
        });

        binding.btnRetrySession.setOnClickListener(v -> {
            binding.tvLoginError.setVisibility(View.GONE);
            binding.btnRetrySession.setVisibility(View.GONE);
            if (authViewModel.isUserSignedIn()) {
                authViewModel.verifyExistingSession();
            }
        });

        binding.btnGoToRegister.setOnClickListener(v -> {
            if (authViewModel.isUserSignedIn()) {
                authViewModel.logout();
            }
            startActivity(new Intent(this, RegisterActivity.class));
        });
    }

    private void observeViewModel() {
        authViewModel.getSessionRouteState().observe(this, resource -> {
            if (resource == null) {
                return;
            }
            if (resource.getStatus() == Resource.Status.LOADING) {
                binding.layoutSessionCheck.setVisibility(View.VISIBLE);
                binding.cardLoginForm.setVisibility(View.GONE);
                binding.layoutRegisterFooter.setVisibility(View.GONE);
            } else if (resource.getStatus() == Resource.Status.SUCCESS
                    && resource.getData() != null) {
                navigateToDestination(resource.getData());
            } else if (resource.getStatus() == Resource.Status.ERROR) {
                binding.layoutSessionCheck.setVisibility(View.GONE);
                binding.cardLoginForm.setVisibility(View.VISIBLE);
                binding.layoutRegisterFooter.setVisibility(View.VISIBLE);
                showError(resource.getMessage());
                binding.btnRetrySession.setVisibility(View.VISIBLE);
            }
        });

        authViewModel.getLoginState().observe(this, resource -> {
            if (resource == null) {
                return;
            }
            boolean isLoading = resource.getStatus() == Resource.Status.LOADING;
            setLoginLoading(isLoading);

            if (resource.getStatus() == Resource.Status.SUCCESS && resource.getData() != null) {
                navigateToDestination(resource.getData());
            } else if (resource.getStatus() == Resource.Status.ERROR) {
                showError(resource.getMessage());
            }
        });
    }

    private void navigateToDestination(@NonNull AuthViewModel.AuthNavigationResult navResult) {
        Intent intent;
        if (navResult.getDestination() == AuthViewModel.Destination.DASHBOARD) {
            intent = new Intent(this, MainActivity.class);
        } else {
            intent = new Intent(this, ProfileSetupActivity.class);
            intent.putExtra(ProfileSetupActivity.EXTRA_IS_EDIT_MODE, false);
            if (navResult.getPrefillDisplayName() != null) {
                intent.putExtra(
                        ProfileSetupActivity.EXTRA_PREFILL_NAME,
                        navResult.getPrefillDisplayName()
                );
            }
        }
        intent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK | Intent.FLAG_ACTIVITY_CLEAR_TASK);
        startActivity(intent);
        finish();
    }

    private void setLoginLoading(boolean isLoading) {
        binding.progressLogin.setVisibility(isLoading ? View.VISIBLE : View.GONE);
        binding.btnLogin.setEnabled(!isLoading);
        binding.btnGoToRegister.setEnabled(!isLoading);
        binding.etEmail.setEnabled(!isLoading);
        binding.etPassword.setEnabled(!isLoading);
        if (isLoading) {
            binding.tvLoginError.setVisibility(View.GONE);
            binding.btnRetrySession.setVisibility(View.GONE);
        }
    }

    private void clearFieldErrors() {
        binding.tilEmail.setError(null);
        binding.tilPassword.setError(null);
        binding.tvLoginError.setVisibility(View.GONE);
    }

    private void showError(String message) {
        if (message == null || message.trim().isEmpty()) {
            return;
        }
        binding.tvLoginError.setText(message);
        binding.tvLoginError.setVisibility(View.VISIBLE);
    }
}
