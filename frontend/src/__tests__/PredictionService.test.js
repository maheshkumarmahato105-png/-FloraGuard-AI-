import { afterEach, describe, expect, it, vi } from 'vitest';
import { submitPrediction, validateBackendPredictionResponse } from '../services/predictionService';
import * as api from '../services/api';
import { ApiError } from '../services/api';

describe('PredictionService — real inference enforcement & zero false-diagnosis guarantee', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  const dummyFile = new File([new Uint8Array(1024)], 'leaf.jpg', { type: 'image/jpeg' });

  it('rejects with service_unavailable on backend timeout and NEVER fabricates a disease', async () => {
    vi.spyOn(api, 'apiUpload').mockRejectedValue(
      new ApiError({
        message: 'The prediction request timed out.',
        status: 0,
        errorCode: 'timeout',
        isTimeout: true,
      })
    );

    try {
      await submitPrediction(dummyFile);
      expect.fail('submitPrediction should have thrown on timeout');
    } catch (err) {
      expect(err).toBeInstanceOf(ApiError);
      expect(err.message).toBe(
        "We couldn't analyze this image because the diagnosis service is unavailable. Please try again."
      );
      expect(err.errorCode).toBe('service_unavailable');
      expect(err.isTimeout).toBe(true);
      // Guarantee NO disease name was fabricated in the error or return
      expect(JSON.stringify(err)).not.toMatch(/early_blight|late_blight|rust|disease_detected/i);
    }
  });

  it('rejects with service_unavailable on network failure and NEVER fabricates a disease', async () => {
    vi.spyOn(api, 'apiUpload').mockRejectedValue(
      new ApiError({
        message: 'Unable to reach backend.',
        status: 0,
        errorCode: 'network_error',
        isNetworkError: true,
      })
    );

    try {
      await submitPrediction(dummyFile);
      expect.fail('submitPrediction should have thrown on network error');
    } catch (err) {
      expect(err).toBeInstanceOf(ApiError);
      expect(err.message).toBe(
        "We couldn't analyze this image because the diagnosis service is unavailable. Please try again."
      );
      expect(err.errorCode).toBe('service_unavailable');
      expect(err.isNetworkError).toBe(true);
      expect(JSON.stringify(err)).not.toMatch(/tomato|potato|corn|disease_detected/i);
    }
  });

  it('rejects with service_unavailable on HTTP 500 / 503 error and NEVER fabricates a disease', async () => {
    vi.spyOn(api, 'apiUpload').mockRejectedValue(
      new ApiError({
        message: 'Model checkpoint unavailable.',
        status: 503,
        errorCode: 'model_unavailable',
      })
    );

    try {
      await submitPrediction(dummyFile);
      expect.fail('submitPrediction should have thrown on HTTP 503');
    } catch (err) {
      expect(err).toBeInstanceOf(ApiError);
      expect(err.message).toBe(
        "We couldn't analyze this image because the diagnosis service is unavailable. Please try again."
      );
      expect(err.errorCode).toBe('service_unavailable');
      expect(err.status).toBe(503);
      expect(JSON.stringify(err)).not.toMatch(/tomato|blight/i);
    }
  });

  it('rejects with malformed_response when backend returns empty or invalid structure', async () => {
    // 1. Null / empty response
    vi.spyOn(api, 'apiUpload').mockResolvedValue(null);
    await expect(submitPrediction(dummyFile)).rejects.toMatchObject({
      errorCode: 'malformed_response',
      message: expect.stringMatching(/invalid response/i),
    });

    // 2. Unrecognized status
    vi.spyOn(api, 'apiUpload').mockResolvedValue({
      request_id: 'req-bad-status',
      status: 'unknown_status',
    });
    await expect(submitPrediction(dummyFile)).rejects.toMatchObject({
      errorCode: 'malformed_response',
      message: expect.stringMatching(/unrecognized status/i),
    });

    // 3. Status 'success' but missing prediction payload
    vi.spyOn(api, 'apiUpload').mockResolvedValue({
      request_id: 'req-missing-pred',
      status: 'success',
      prediction: null,
      uncertainty: { is_uncertain: false },
    });
    await expect(submitPrediction(dummyFile)).rejects.toMatchObject({
      errorCode: 'malformed_response',
      message: expect.stringMatching(/incomplete prediction/i),
    });

    // 4. Status 'uncertain' but missing uncertainty payload
    vi.spyOn(api, 'apiUpload').mockResolvedValue({
      request_id: 'req-missing-uncertainty',
      status: 'uncertain',
      prediction: null,
      uncertainty: null,
    });
    await expect(submitPrediction(dummyFile)).rejects.toMatchObject({
      errorCode: 'malformed_response',
      message: expect.stringMatching(/invalid uncertainty payload/i),
    });
  });

  it('preserves genuine successful healthy prediction without frontend heuristic mutation', async () => {
    const mockHealthy = {
      request_id: 'req-healthy-1',
      status: 'success',
      message: null,
      prediction: {
        class_name: 'Apple___healthy',
        display_name: 'Apple — Healthy',
        plant_name: 'Apple',
        disease_name: 'Healthy',
        confidence: 0.978,
        is_healthy: true,
        top_predictions: [
          {
            class_name: 'Apple___healthy',
            display_name: 'Apple — Healthy',
            plant_name: 'Apple',
            disease_name: 'Healthy',
            is_healthy: true,
            confidence: 0.978,
          },
        ],
      },
      uncertainty: {
        entropy: 0.12,
        margin: 0.94,
        max_probability: 0.978,
        is_uncertain: false,
        rejection_reasons: [],
      },
      explanation: {
        available: false,
        requested: false,
        method: 'Grad-CAM',
        heatmap_url: null,
        overlay_url: null,
        note: 'Not requested.',
      },
      disease_information: null,
      model_name: 'AgriVision-CNN',
      checkpoint_id: 'ckpt-apple-healthy',
      inference_device: 'cuda',
      created_at: '2026-11-22T12:00:00Z',
    };

    vi.spyOn(api, 'apiUpload').mockResolvedValue(mockHealthy);

    const result = await submitPrediction(dummyFile);
    expect(result).toEqual(mockHealthy);
    expect(result.prediction.is_healthy).toBe(true);
    expect(result.prediction.class_name).toBe('Apple___healthy');
  });

  it('preserves genuine successful disease prediction without frontend heuristic mutation', async () => {
    const mockDisease = {
      request_id: 'req-disease-1',
      status: 'success',
      message: null,
      prediction: {
        class_name: 'Corn___Common_rust',
        display_name: 'Corn — Common Rust',
        plant_name: 'Corn',
        disease_name: 'Common Rust',
        confidence: 0.925,
        is_healthy: false,
        top_predictions: [
          {
            class_name: 'Corn___Common_rust',
            display_name: 'Corn — Common Rust',
            plant_name: 'Corn',
            disease_name: 'Common Rust',
            is_healthy: false,
            confidence: 0.925,
          },
        ],
      },
      uncertainty: {
        entropy: 0.31,
        margin: 0.82,
        max_probability: 0.925,
        is_uncertain: false,
        rejection_reasons: [],
      },
      explanation: {
        available: false,
        requested: false,
        method: 'Grad-CAM',
        heatmap_url: null,
        overlay_url: null,
        note: 'Not requested.',
      },
      disease_information: {
        disease_name: 'Common Rust',
        affected_plant: 'Corn',
        is_healthy: false,
        summary: 'Puccinia sorghi infection.',
        symptoms: ['Brown to cinnamon pustules on both leaf surfaces'],
        prevention: ['Plant resistant hybrid varieties'],
        treatment: ['Fungicide if threshold exceeded'],
        disclaimer: 'Educational information only.',
      },
      model_name: 'AgriVision-CNN',
      checkpoint_id: 'ckpt-corn-rust',
      inference_device: 'cuda',
      created_at: '2026-11-22T12:05:00Z',
    };

    vi.spyOn(api, 'apiUpload').mockResolvedValue(mockDisease);

    const result = await submitPrediction(dummyFile);
    expect(result).toEqual(mockDisease);
    expect(result.prediction.is_healthy).toBe(false);
    expect(result.prediction.class_name).toBe('Corn___Common_rust');
  });

  it('preserves genuine uncertain prediction without fabricating a disease name or treatment', async () => {
    const mockUncertain = {
      request_id: 'req-uncertain-1',
      status: 'uncertain',
      message: 'Top confidence (0.420) is below minimum threshold (0.60).',
      prediction: null,
      uncertainty: {
        entropy: 2.12,
        margin: 0.05,
        max_probability: 0.42,
        is_uncertain: true,
        rejection_reasons: ['Top confidence (0.420) is below minimum threshold (0.60).'],
      },
      explanation: null,
      disease_information: null,
      model_name: 'AgriVision-CNN',
      checkpoint_id: 'ckpt-model',
      inference_device: 'cuda',
      created_at: '2026-11-22T12:10:00Z',
    };

    vi.spyOn(api, 'apiUpload').mockResolvedValue(mockUncertain);

    const result = await submitPrediction(dummyFile);
    expect(result).toEqual(mockUncertain);
    expect(result.status).toBe('uncertain');
    expect(result.prediction).toBeNull();
    expect(result.disease_information).toBeNull();
    expect(result.uncertainty.is_uncertain).toBe(true);
  });
});

