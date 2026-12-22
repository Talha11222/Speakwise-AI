package com.talha.speakwiseai.ui.auth;

import android.content.Intent;
import android.os.Bundle;
import android.view.View;

import androidx.activity.EdgeToEdge;
import androidx.appcompat.app.AppCompatActivity;
import androidx.core.graphics.Insets;
import androidx.core.view.ViewCompat;
import androidx.core.view.WindowInsetsCompat;
import androidx.lifecycle.ViewModelProvider;

import com.talha.speakwiseai.databinding.ActivityRegisterBinding;
import com.talha.speakwiseai.ui.profile.ProfileSetupActivity;
import com.talha.speakwiseai.util.Resource;

/**
 * Activity handling new user registration with Firebase Authentication.
 */
public class RegisterActivity extends AppCompatActivity {

    private ActivityRegisterBinding binding;
    private AuthViewModel authViewModel;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        EdgeToEdge.enable(this);
        binding = ActivityRegisterBinding.inflate(getLayoutInflater());
        setContentView(binding.getRoot());

        ViewCompat.setOnApplyWindowInsetsListener(binding.registerRoot, (v, insets) -> {
            Insets bars = insets.getInsets(
                    WindowInsetsCompat.Type.systemBars() | WindowInsetsCompat.Type.ime()
            );
            v.setPadding(bars.left, bars.top, bars.right, bars.bottom);
            return insets;
        });

        authViewModel = new ViewModelProvider(this).get(AuthViewModel.class);

        setupListeners();
        observeViewModel();
    }

    private void setupListeners() {
        binding.btnRegisterBack.setOnClickListener(v -> finish());
        binding.btnBackToLogin.setOnClickListener(v -> finish());

        View.OnFocusChangeListener scrollToBottomOnFocus = (v, hasFocus) -> {
            if (hasFocus) {
                binding.registerRoot.postDelayed(
                        () -> binding.registerRoot.smoothScrollTo(0, binding.btnRegister.getBottom()),
                        180L
                );
            }
        };
        binding.etRegisterPassword.setOnFocusChangeListener(scrollToBottomOnFocus);
        binding.etConfirmPassword.setOnFocusChangeListener(scrollToBottomOnFocus);

        binding.btnRegister.setOnClickListener(v -> {
            binding.tvRegisterError.setVisibility(View.GONE);
            String displayName = binding.etDisplayName.getText() != null
                    ? binding.etDisplayName.getText().toString()
                    : "";
            String email = binding.etRegisterEmail.getText() != null
                    ? binding.etRegisterEmail.getText().toString()
                    : "";
            String password = binding.etRegisterPassword.getText() != null
                    ? binding.etRegisterPassword.getText().toString()
                    : "";
            String confirmPassword = binding.etConfirmPassword.getText() != null
                    ? binding.etConfirmPassword.getText().toString()
                    : "";

            authViewModel.register(displayName, email, password, confirmPassword);
        });
    }

    private void observeViewModel() {
        authViewModel.getRegisterState().observe(this, resource -> {
            if (resource == null) {
                return;
            }
            boolean isLoading = resource.getStatus() == Resource.Status.LOADING;
            setRegisterLoading(isLoading);

            if (resource.getStatus() == Resource.Status.SUCCESS && resource.getData() != null) {
                Intent intent = new Intent(this, ProfileSetupActivity.class);
                intent.putExtra(ProfileSetupActivity.EXTRA_IS_EDIT_MODE, false);
                intent.putExtra(
                        ProfileSetupActivity.EXTRA_PREFILL_NAME,
                        resource.getData().getPrefillDisplayName()
                );
                intent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK | Intent.FLAG_ACTIVITY_CLEAR_TASK);
                startActivity(intent);
                finish();
            } else if (resource.getStatus() == Resource.Status.ERROR) {
                String message = resource.getMessage();
                if (message != null && !message.trim().isEmpty()) {
                    binding.tvRegisterError.setText(message);
                    binding.tvRegisterError.setVisibility(View.VISIBLE);
                }
            }
        });
    }

    private void setRegisterLoading(boolean isLoading) {
        binding.progressRegister.setVisibility(isLoading ? View.VISIBLE : View.GONE);
        binding.btnRegister.setEnabled(!isLoading);
        binding.btnBackToLogin.setEnabled(!isLoading);
        binding.btnRegisterBack.setEnabled(!isLoading);
        binding.etDisplayName.setEnabled(!isLoading);
        binding.etRegisterEmail.setEnabled(!isLoading);
        binding.etRegisterPassword.setEnabled(!isLoading);
        binding.etConfirmPassword.setEnabled(!isLoading);
    }
}
