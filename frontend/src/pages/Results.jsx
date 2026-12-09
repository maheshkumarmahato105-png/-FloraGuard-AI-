import { useCallback, useEffect, useState } from 'react';
import { Link, useLocation, useParams } from 'react-router-dom';
import { ArrowLeft, BookOpen, History as HistoryIcon, Printer, ScanSearch } from 'lucide-react';
import PageContainer from '../components/layout/PageContainer';
import LoadingSpinner from '../components/common/LoadingSpinner';
import ErrorMessage from '../components/common/ErrorMessage';
import PredictionCard from '../components/results/PredictionCard';
import ConfidenceDisplay from '../components/results/ConfidenceDisplay';
import TopPredictions from '../components/results/TopPredictions';
import GradCAMViewer from '../components/results/GradCAMViewer';
import DiseaseInformation from '../components/results/DiseaseInformation';
import { getHistoryRecord } from '../services/historyService';
import { readPredictionCache } from '../services/predictionService';
import { formatClassLabel } from '../utils/formatters';

const HARD_REJECTED_STATUSES = new Set([
  'non_plant',
  'poor_image_quality',
  'poor_quality',
  'leaf_verification_unavailable',
  'unsupported_plant',
]);

/**
 * Normalizes a HistoryRecordResponse from GET /api/v1/history/{request_id}
 * into the same UI shape as POST /api/v1/predict without fabricating missing fields.
 */
function normalizeHistoryRecord(record) {
  if (!record) return null;
  const rawStatus = record.status || 'uncertain';
  const isUncertain = rawStatus === 'uncertain' || Boolean(record.is_uncertain);
  const topPreds = Array.isArray(record.top_predictions) ? record.top_predictions : [];
  const top1 = topPreds[0];
  const hasCandidatePrediction =
    !HARD_REJECTED_STATUSES.has(rawStatus) && Boolean(record.predicted_class || top1);

  return {
    request_id: record.request_id,
    status: isUncertain && !HARD_REJECTED_STATUSES.has(rawStatus) ? 'uncertain' : rawStatus,
    message: isUncertain
      ? record.rejection_reason ||
        'This prediction did not meet full reliability thresholds; review candidates cautiously.'
      : null,
    prediction: hasCandidatePrediction
      ? {
          class_name: record.predicted_class || top1?.class_name,
          display_name: top1?.display_name || formatClassLabel(record.predicted_class || top1?.class_name),
          plant_name: top1?.plant_name || null,
          disease_name: top1?.disease_name || null,
          confidence: record.confidence ?? top1?.confidence ?? null,
          top_predictions: topPreds,
          is_healthy: Boolean(record.is_healthy ?? top1?.is_healthy),
        }
      : null,
    uncertainty: {
      entropy: record.entropy,
      margin: record.margin,
      max_probability: record.confidence ?? top1?.confidence ?? null,
      is_uncertain: isUncertain,
      confidence_tier: isUncertain ? 'low' : 'high',
      rejection_reasons: record.rejection_reason ? [record.rejection_reason] : [],
    },
    explanation: {
      available: Boolean(record.explanation_available && (record.heatmap_url || record.overlay_url)),
      requested: Boolean(record.explanation_available),
      method: record.explanation_method || 'Grad-CAM',
      heatmap_url: record.heatmap_url || null,
      overlay_url: record.overlay_url || null,
      note:
        'Grad-CAM highlights approximate AI attention regions and is NOT a verified pixel-level disease segmentation mask.',
    },
    disease_information: hasCandidatePrediction ? record.disease_information || null : null,
    model_name: record.model_name,
    checkpoint_id: record.checkpoint_id,
    inference_device: null,
    created_at: record.created_at,
  };
}

export function Results() {
  const { requestId } = useParams();
  const location = useLocation();

  const [result, setResult] = useState(null);
  const [originalImageUrl, setOriginalImageUrl] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  const loadResult = useCallback(
    async (signal) => {
      setLoading(true);
      setError(null);

      const routeState = location.state;
      if (routeState?.predictionPayload?.request_id === requestId) {
        setResult(routeState.predictionPayload);
        setOriginalImageUrl(routeState.previewDataUrl || null);
        setLoading(false);
        return;
      }

      const cached = readPredictionCache(requestId);
      if (cached?.response?.request_id === requestId) {
        setResult(cached.response);
        setOriginalImageUrl(cached.previewDataUrl || null);
        setLoading(false);
        return;
      }

      try {
        const record = await getHistoryRecord(requestId, { signal });
        setResult(normalizeHistoryRecord(record));
        setOriginalImageUrl(null);
      } catch (err) {
        if (err?.errorCode === 'aborted') return;
        setResult(null);
        setError(
          err?.isNetworkError || err?.isTimeout || err?.status === 503 || (err?.status && err.status >= 500)
            ? "We couldn't analyze this image because the diagnosis service is unavailable. Please try again."
            : err?.message || 'Unable to load this prediction record.'
        );
      } finally {
        setLoading(false);
      }
    },
    [location.state, requestId]
  );

  useEffect(() => {
    const controller = new AbortController();
    loadResult(controller.signal);
    return () => controller.abort();
  }, [loadResult]);

  if (loading) {
    return (
      <PageContainer>
        <div style={{ minHeight: '50vh', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
          <LoadingSpinner label="Loading diagnostic results…" />
        </div>
      </PageContainer>
    );
  }

  if (error) {
    return (
      <PageContainer title="Prediction Result Unavailable">
        <div style={{ maxWidth: 720 }}>
          <ErrorMessage
            title="Could not load prediction results"
            message={error}
            recoveryHint="Confirm the Request ID exists in scan history and that the FastAPI backend is online."
            onRetry={() => loadResult()}
          />
          <div style={{ marginTop: 20, display: 'flex', flexWrap: 'wrap', gap: 10 }}>
            <Link to="/detection" className="btn btn-primary">
              <ScanSearch size={16} aria-hidden="true" />
              Analyze Another Leaf
            </Link>
            <Link to="/history" className="btn btn-secondary">
              <ArrowLeft size={16} aria-hidden="true" />
              Back to History
            </Link>
          </div>
        </div>
      </PageContainer>
    );
  }

  if (!result) return null;

  const isUncertain = Boolean(
    result.status === 'uncertain' || result.uncertainty?.is_uncertain
  );
  const isHardRejected = Boolean(
    HARD_REJECTED_STATUSES.has(result.status) || !result.prediction
  );

  return (
    <PageContainer
      actions={
        <div className="no-print" style={{ display: 'flex', flexWrap: 'wrap', gap: 8 }}>
          <Link to="/history" className="btn btn-secondary btn-sm">
            <HistoryIcon size={15} aria-hidden="true" />
            History
          </Link>
          <button type="button" className="btn btn-secondary btn-sm" onClick={() => window.print()}>
            <Printer size={15} aria-hidden="true" />
            Print / Save PDF
          </button>
          <Link to="/detection" className="btn btn-primary btn-sm">
            <ScanSearch size={15} aria-hidden="true" />
            Try Another Image
          </Link>
        </div>
      }
    >
      <div style={{ marginBottom: 16, display: 'flex', flexWrap: 'wrap', alignItems: 'center', justifyContent: 'space-between', gap: 8 }}>
        <div className="mono" style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>
          Request ID: {result.request_id || requestId}
        </div>
        <Link to="/diseases" className="btn btn-ghost btn-sm no-print">
          <BookOpen size={14} aria-hidden="true" />
          Browse Disease Library
        </Link>
      </div>

      <div className="two-col-grid">
        <div style={{ display: 'flex', flexDirection: 'column', gap: 20 }}>
          <PredictionCard result={result} />

          {!isHardRejected ? (
            <>
              <ConfidenceDisplay
                confidence={result.prediction?.confidence}
                uncertainty={result.uncertainty}
                isUncertain={isUncertain}
                predictedClass={result.prediction?.class_name}
              />
              <TopPredictions
                predictions={result.prediction?.top_predictions || []}
                isUncertain={isUncertain}
                oodDetected={Boolean(result.uncertainty?.ood_detected)}
              />
            </>
          ) : null}
        </div>

        <div style={{ display: 'flex', flexDirection: 'column', gap: 20 }}>
          {isHardRejected ? (
            originalImageUrl ? (
              <section className="card" aria-label="Submitted image preview">
                <div className="card-header">
                  <div>
                    <h2 className="card-title">Submitted Image</h2>
                    <p className="card-subtitle">
                      Displayed locally for review alongside rejection details.
                    </p>
                  </div>
                </div>
                <div className="xai-stage">
                  <img
                    src={originalImageUrl}
                    alt="Submitted plant leaf photograph"
                    className="xai-image"
                  />
                </div>
              </section>
            ) : null
          ) : (
            <GradCAMViewer
              originalImageUrl={originalImageUrl}
              explanation={result.explanation}
              isUncertain={false}
            />
          )}
        </div>
      </div>

      {!isHardRejected ? (
        <div style={{ marginBottom: 24 }}>
          <DiseaseInformation
            diseaseInfo={result.disease_information}
            isUncertain={isUncertain}
          />
        </div>
      ) : null}

      <div className="xai-caption" style={{ marginTop: 8 }}>
        <strong>Important Limitations &amp; Disclaimer:</strong> FloraGuard AI provides AI-assisted
        plant disease screening for educational and decision-support use only. Model AI confidence is
        NOT a guarantee of correctness or a disease severity percentage (tested PlantVillage lab
        accuracy: 97.14% Top-1 / 99.64% Top-3; unseen PlantDoc field test N = 236: 29.66% Top-1 /
        63.14% Top-3). Consult certified pathology or local agricultural extension specialists before
        applying chemical treatments.
      </div>
    </PageContainer>
  );
}

export default Results;
