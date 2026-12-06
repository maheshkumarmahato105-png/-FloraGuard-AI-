import { API_V1_PREFIX, apiUpload, ApiError, DEFAULT_TIMEOUT_MS } from './api';

const CACHE_PREFIX = 'plantdiseaseai_result_';
const memoryCache = new Map();

/**
 * Validates the raw backend JSON against the expected PredictionResponse schema.
 * Throws ApiError('malformed_response') if required fields are missing or corrupted.
 */
export function validateBackendPredictionResponse(data) {
  if (!data || typeof data !== 'object') {
    throw new ApiError({
      message: "We couldn't analyze this image because the diagnosis service returned an invalid response. Please try again.",
      status: 502,
      errorCode: 'malformed_response',
    });
  }

  if (typeof data.request_id !== 'string' || !data.request_id.trim()) {
    throw new ApiError({
      message: "We couldn't analyze this image because the diagnosis service returned an invalid response. Please try again.",
      status: 502,
      errorCode: 'malformed_response',
    });
  }

  const VALID_STATUSES = [
    'healthy',
    'disease_detected',
    'success',
    'uncertain',
    'non_plant',
    'leaf_verification_unavailable',
    'poor_image_quality',
    'poor_quality',
    'unsupported_plant',
    'model_unavailable',
  ];

  if (!VALID_STATUSES.includes(data.status)) {
    throw new ApiError({
      message: "We couldn't analyze this image because the diagnosis service returned an unrecognized status. Please try again.",
      status: 502,
      errorCode: 'malformed_response',
    });
  }

  // When status indicates a confident prediction, must have a valid prediction object with class_name and confidence
  if (data.status === 'healthy' || data.status === 'disease_detected' || data.status === 'success') {
    if (!data.prediction || typeof data.prediction !== 'object') {
      throw new ApiError({
        message: "We couldn't analyze this image because the diagnosis service returned an incomplete prediction. Please try again.",
        status: 502,
        errorCode: 'malformed_response',
      });
    }
    if (typeof data.prediction.class_name !== 'string' || typeof data.prediction.confidence !== 'number') {
      throw new ApiError({
        message: "We couldn't analyze this image because the diagnosis service returned invalid prediction metrics. Please try again.",
        status: 502,
        errorCode: 'malformed_response',
      });
    }
  }

  // When status indicates rejected/uncertain, uncertainty must be an object with is_uncertain: true
  if (
    data.status === 'uncertain' ||
    data.status === 'non_plant' ||
    data.status === 'leaf_verification_unavailable' ||
    data.status === 'poor_image_quality' ||
    data.status === 'poor_quality' ||
    data.status === 'unsupported_plant'
  ) {
    if (!data.uncertainty || typeof data.uncertainty !== 'object' || !data.uncertainty.is_uncertain) {
      throw new ApiError({
        message: "We couldn't analyze this image because the diagnosis service returned an invalid uncertainty payload. Please try again.",
        status: 502,
        errorCode: 'malformed_response',
      });
    }
  }

  return data;
}

/**
 * Submit a plant leaf image to POST /api/v1/predict.
 *
 * Strictly relies on real backend model inference.
 * Never fabricates disease diagnoses, fallbacks, or confidence values.
 */
export async function submitPrediction(
  file,
  {
    generateExplanation = false,
    onProgress,
    timeoutMs = DEFAULT_TIMEOUT_MS,
    signal,
    fileName = null,
  } = {}
) {
  const name = fileName || file?.name || 'captured-leaf.jpg';
  const formData = new FormData();
  formData.append('file', file, name);

  const queryParam = generateExplanation ? '?generate_explanation=true' : '?generate_explanation=false';
  let backendResponse;

  try {
    backendResponse = await apiUpload(
      `${API_V1_PREFIX}/predict${queryParam}`,
      formData,
      {
        onProgress: (pct) => {
          if (onProgress) onProgress(pct);
        },
        timeoutMs: Math.min(timeoutMs, 60000),
        signal,
      }
    );
  } catch (apiErr) {
    if (apiErr?.errorCode === 'aborted') {
      throw apiErr;
    }

    // Map network errors, timeouts, 503, and server errors to clear service-unavailable state
    if (
      apiErr?.isNetworkError ||
      apiErr?.isTimeout ||
      apiErr?.status === 503 ||
      (apiErr?.status && apiErr.status >= 500)
    ) {
      throw new ApiError({
        message: "We couldn't analyze this image because the diagnosis service is unavailable. Please try again.",
        status: apiErr?.status || 503,
        errorCode: 'service_unavailable',
        requestId: apiErr?.requestId || null,
        isNetworkError: Boolean(apiErr?.isNetworkError),
        isTimeout: Boolean(apiErr?.isTimeout),
      });
    }

    // Pass through client validation errors (e.g. 400, 413, 415, 422) with their friendly message
    throw apiErr;
  }

  // Validate the response schema to prevent corrupted/malformed responses from reaching the UI
  return validateBackendPredictionResponse(backendResponse);
}

/**
 * Cache a real prediction response + local image preview in sessionStorage keyed by request_id
 * so refreshing /results/:requestId preserves disease_information and the original preview.
 */
export function savePredictionCache(requestId, payload) {
  if (!requestId || !payload) return;
  memoryCache.set(requestId, payload);
  try {
    window.sessionStorage.setItem(`${CACHE_PREFIX}${requestId}`, JSON.stringify(payload));
  } catch {
    // If storage quota exceeded, store without large data URL preview
    try {
      const { previewDataUrl, ...withoutImage } = payload;
      window.sessionStorage.setItem(`${CACHE_PREFIX}${requestId}`, JSON.stringify(withoutImage));
    } catch {
      // Retained in memoryCache
    }
  }
}

export function readPredictionCache(requestId) {
  if (!requestId) return null;
  if (memoryCache.has(requestId)) {
    return memoryCache.get(requestId);
  }
  try {
    const raw = window.sessionStorage.getItem(`${CACHE_PREFIX}${requestId}`);
    if (raw) {
      const parsed = JSON.parse(raw);
      memoryCache.set(requestId, parsed);
      return parsed;
    }
  } catch {
    // Ignore
  }
  return null;
}

export function removePredictionCache(requestId) {
  if (!requestId) return;
  memoryCache.delete(requestId);
  try {
    window.sessionStorage.removeItem(`${CACHE_PREFIX}${requestId}`);
  } catch {
    // Ignore
  }
}
