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

const REJECTED_STATUSES = new Set([
  'uncertain',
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
  const isRejected = REJECTED_STATUSES.has(rawStatus) || Boolean(record.is_uncertain);
  const topPreds = Array.isArray(record.top_predictions) ? record.top_predictions : [];
  const top1 = topPreds[0];

  return {
    request_id: record.request_id,
    status: isRejected
      ? REJECTED_STATUSES.has(rawStatus)
        ? rawStatus
        : 'uncertain'
      : rawStatus,
    message: isRejected
      ? record.rejection_reason ||
        'This prediction did not meet reliability thresholds and was safely rejected.'
      : null,
    prediction: isRejected
      ? null
      : {
          class_name: record.predicted_class,
          display_name: top1?.display_name || formatClassLabel(record.predicted_class),
          plant_name: top1?.plant_name || null,
          disease_name: top1?.disease_name || null,
          confidence: record.confidence,
          top_predictions: topPreds,
          is_healthy: Boolean(record.is_healthy),
        },
    uncertainty: {
      entropy: record.entropy,
      margin: record.margin,
      max_probability: record.confidence ?? top1?.confidence ?? null,
      is_uncertain: isRejected,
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
    disease_information: isRejected ? null : record.disease_information || null,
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

  const isRejected = Boolean(
    REJECTED_STATUSES.has(result.status) || result.uncertainty?.is_uncertain || !result.prediction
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
            Analyze Another Image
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

          {!isRejected ? (
            <>
              <ConfidenceDisplay
                confidence={result.prediction?.confidence}
                uncertainty={result.uncertainty}
                isUncertain={false}
              />
              <TopPredictions
                predictions={result.prediction?.top_predictions || []}
                isUncertain={false}
              />
            </>
          ) : null}
        </div>

        <div style={{ display: 'flex', flexDirection: 'column', gap: 20 }}>
          {isRejected ? (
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

      {!isRejected ? (
        <div style={{ marginBottom: 24 }}>
          <DiseaseInformation diseaseInfo={result.disease_information} isUncertain={false} />
        </div>
      ) : null}

      <div className="xai-caption" style={{ marginTop: 8 }}>
        <strong>Scientific &amp; Agronomic Disclaimer:</strong> FloraGuard AI provides AI-assisted
        plant disease screening for educational and decision-support use only. Model confidence is
        not a disease severity percentage and does not replace certified laboratory pathology or
        local agricultural extension consultation.
      </div>
    </PageContainer>
  );
}

export default Results;
