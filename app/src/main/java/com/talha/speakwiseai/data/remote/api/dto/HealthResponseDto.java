package com.talha.speakwiseai.data.remote.api.dto;

import androidx.annotation.Nullable;

import com.google.gson.annotations.SerializedName;

/**
 * DTO matching FastAPI's minimal `GET /api/v1/health` response.
 */
public class HealthResponseDto {

    @SerializedName("status")
    private String status;

    @SerializedName("service")
    private String service;

    @SerializedName("version")
    private String version;

    @Nullable
    public String getStatus() {
        return status;
    }

    @Nullable
    public String getService() {
        return service;
    }

    @Nullable
    public String getVersion() {
        return version;
    }

    public boolean isHealthy() {
        return "ok".equalsIgnoreCase(status);
    }
}
