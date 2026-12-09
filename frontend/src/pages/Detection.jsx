import { useEffect, useState } from 'react';
import { Link, useNavigate, useSearchParams } from 'react-router-dom';
import { AlertTriangle, Camera, CheckCircle2, Eye, ScanSearch, Upload } from 'lucide-react';
import PageContainer from '../components/layout/PageContainer';
import ImageUploader from '../components/detection/ImageUploader';
import CameraCapture from '../components/detection/CameraCapture';
import ImagePreview from '../components/detection/ImagePreview';
import DetectionProgress from '../components/detection/DetectionProgress';
import ErrorMessage from '../components/common/ErrorMessage';
import { usePrediction } from '../hooks/usePrediction';
import { useToast } from '../context/ToastContext';
import { formatBytes } from '../utils/formatters';
import { optimizeImageForUpload } from '../utils/imageOptimizer';
import { DEFAULT_ALLOWED_FORMATS, DEFAULT_MAX_UPLOAD_BYTES } from '../utils/validators';

export function Detection({ healthState }) {
  const navigate = useNavigate();
  const [searchParams, setSearchParams] = useSearchParams();
  const { addToast } = useToast();
  const { health, systemInfo, error: healthError, refresh: refreshHealth } = healthState;

  const initialMode = searchParams.get('mode') === 'camera' ? 'camera' : 'upload';
  const [inputMode, setInputMode] = useState(initialMode);
  const [selectedFile, setSelectedFile] = useState(null);
  const [optimizedFile, setOptimizedFile] = useState(null);
  const [optimizationMeta, setOptimizationMeta] = useState(null);
  const [isOptimizing, setIsOptimizing] = useState(false);
  const [optimizationError, setOptimizationError] = useState(null);
  const [fileSource, setFileSource] = useState('upload');
  const [generateExplanation, setGenerateExplanation] = useState(true);

  const {
    stage,
    uploadProgress,
    isSubmitting,
    error: predictionError,
    predict,
    cancel,
    reset: resetPrediction,
  } = usePrediction();

  useEffect(() => {
    const paramMode = searchParams.get('mode');
    if (paramMode === 'camera' || paramMode === 'upload') {
      setInputMode(paramMode);
    }
  }, [searchParams]);

  const maxBytes = systemInfo?.max_upload_size_bytes || DEFAULT_MAX_UPLOAD_BYTES;
  const supportedFormats = systemInfo?.supported_image_formats || DEFAULT_ALLOWED_FORMATS;

  const handleModeChange = (nextMode) => {
    setInputMode(nextMode);
    setSearchParams(nextMode === 'camera' ? { mode: 'camera' } : {});
  };

  const handleFileSelected = async (file, source) => {
    resetPrediction();
    setOptimizationError(null);
    setSelectedFile(file);
    setOptimizedFile(null);
    setOptimizationMeta(null);
    setFileSource(source);
    setIsOptimizing(true);

    try {
      const opt = await optimizeImageForUpload(file);
      setOptimizedFile(opt.file);
      setOptimizationMeta(opt);
    } catch (err) {
      setSelectedFile(null);
      setOptimizedFile(null);
      setOptimizationMeta(null);
      setOptimizationError(err?.message || 'Selected image could not be processed.');
    } finally {
      setIsOptimizing(false);
    }
  };

  const handleRemoveFile = () => {
    resetPrediction();
    setSelectedFile(null);
    setOptimizedFile(null);
    setOptimizationMeta(null);
    setOptimizationError(null);
  };

  const handleRetake = () => {
    resetPrediction();
    setSelectedFile(null);
    setOptimizedFile(null);
    setOptimizationMeta(null);
    setOptimizationError(null);
    handleModeChange('camera');
  };

  const handleAnalyze = async () => {
    const fileToSubmit = optimizedFile || selectedFile;
    if (!fileToSubmit || isSubmitting || isOptimizing) return;

    const enriched = await predict(fileToSubmit, {
      generateExplanation,
      fileName: fileToSubmit.name || selectedFile?.name,
    });
    if (!enriched?.response?.request_id) {
      return;
    }

    const respStatus = enriched.response.status;
    const isUncertain = respStatus === 'uncertain' || Boolean(enriched.response.uncertainty?.is_uncertain);
    let toastType = 'success';
    let toastTitle = 'Analysis complete';
    let toastMsg = `Classified as ${enriched.response.prediction?.display_name || enriched.response.prediction?.disease_name || 'Plant Leaf Analysis'}`;

    if (respStatus === 'non_plant') {
      toastType = 'error';
      toastTitle = 'Non-plant image detected';
      toastMsg = 'No recognizable plant leaf was found in this image.';
    } else if (respStatus === 'poor_image_quality' || respStatus === 'poor_quality') {
      toastType = 'warning';
      toastTitle = 'Image quality too low';
      toastMsg = 'The image is too blurry, dark, or low-contrast for reliable screening.';
    } else if (respStatus === 'leaf_verification_unavailable' || respStatus === 'unsupported_plant') {
      toastType = 'warning';
      toastTitle = 'Leaf verification unavailable';
      toastMsg = 'The uploaded sample could not be verified as a supported plant leaf.';
    } else if (isUncertain) {
      toastType = 'warning';
      toastTitle = 'Uncertain prediction';
      toastMsg = enriched.response.prediction
        ? 'Low certainty or out-of-domain signal — showing leading possibilities with caution.'
        : 'Reliability thresholds were not met; no diagnosis was assigned.';
    }

    addToast({
      type: toastType,
      title: toastTitle,
      message: toastMsg,
    });

    navigate(`/results/${encodeURIComponent(enriched.response.request_id)}`, {
      state: {
        predictionPayload: enriched.response,
        previewDataUrl: enriched.previewDataUrl,
        originalFileName: enriched.originalFileName,
      },
    });
  };

  return (
    <PageContainer
      title="Plant Disease Detection"
      subtitle="For best results, upload a clear, well-lit photograph of one plant leaf. Keep the affected area visible and avoid blurry images."
      actions={
        <Link to="/diseases" className="btn btn-secondary btn-sm">
          View 38 Supported Classes
        </Link>
      }
    >
      {healthError ? (
        <div style={{ marginBottom: 20 }}>
          <ErrorMessage
            title="Backend connection offline"
            message={healthError}
            recoveryHint="Confirm the FastAPI backend is running before submitting a leaf photograph."
            onRetry={refreshHealth}
            retryLabel="Retry connection"
          />
        </div>
      ) : null}

      {health && !health.model_ready ? (
        <div className="alert alert-warning" role="status" style={{ marginBottom: 20 }}>
          <AlertTriangle size={20} className="alert-icon" aria-hidden="true" />
          <div className="alert-body">
            <p className="alert-title">Inference model unavailable on backend</p>
            <p className="alert-text">
              {health.model_status_detail} Submitting an image now will return an explicit HTTP 503
              error rather than a fabricated prediction.
            </p>
          </div>
        </div>
      ) : null}

      <div className="two-col-grid">
        <section className="card" aria-label="Leaf image input">
          <div className="card-header" style={{ flexWrap: 'wrap' }}>
            <div>
              <h2 className="card-title">1. Upload or Capture Leaf Photo</h2>
              <p className="card-subtitle">
                Supported formats: {supportedFormats.join(', ')} · Max {formatBytes(maxBytes)}
              </p>
            </div>

            <div className="tabs" role="tablist" aria-label="Image input method">
              <button
                type="button"
                role="tab"
                aria-selected={inputMode === 'upload'}
                className={`tab-btn${inputMode === 'upload' ? ' active' : ''}`}
                disabled={isSubmitting}
                onClick={() => handleModeChange('upload')}
              >
                <Upload size={15} aria-hidden="true" />
                Upload File
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={inputMode === 'camera'}
                className={`tab-btn${inputMode === 'camera' ? ' active' : ''}`}
                disabled={isSubmitting}
                onClick={() => handleModeChange('camera')}
              >
                <Camera size={15} aria-hidden="true" />
                Live Camera
              </button>
            </div>
          </div>

          {selectedFile ? (
            <ImagePreview
              file={selectedFile}
              source={fileSource}
              optimizationMeta={optimizationMeta}
              isOptimizing={isOptimizing}
              maxBytes={maxBytes}
              supportedFormats={supportedFormats}
              onReplace={handleFileSelected}
              onRemove={handleRemoveFile}
              onRetake={handleRetake}
              disabled={isSubmitting || isOptimizing}
            />
          ) : inputMode === 'upload' ? (
            <ImageUploader
              onFileSelected={handleFileSelected}
              maxBytes={maxBytes}
              supportedFormats={supportedFormats}
              disabled={isSubmitting}
            />
          ) : (
            <CameraCapture
              onPhotoCaptured={handleFileSelected}
              onSwitchToUpload={() => handleModeChange('upload')}
              disabled={isSubmitting}
            />
          )}

          {optimizationError ? (
            <div style={{ marginTop: 16 }}>
              <ErrorMessage
                title="Invalid image"
                message={optimizationError}
                recoveryHint={`Choose a readable ${supportedFormats.join(', ')} image under ${formatBytes(maxBytes)}.`}
              />
            </div>
          ) : null}

          <DetectionProgress
            stage={stage}
            uploadProgress={uploadProgress}
            onCancel={cancel}
          />

          {predictionError ? (
            <div style={{ marginTop: 16 }}>
              <ErrorMessage
                title={
                  predictionError.status === 503 && predictionError.errorCode === 'model_unavailable'
                    ? 'AI model unavailable (HTTP 503)'
                    : predictionError.status === 503 || predictionError.errorCode === 'service_unavailable'
                      ? 'Diagnosis service unavailable'
                      : predictionError.isTimeout
                        ? 'Prediction request timed out'
                        : predictionError.isNetworkError
                          ? 'Backend unreachable'
                          : [400, 413, 415, 422].includes(predictionError.status)
                            ? 'Invalid image'
                            : 'Prediction failed'
                }
                message={predictionError.message}
                recoveryHint={
                  predictionError.status === 503 && predictionError.errorCode === 'model_unavailable'
                    ? 'Ensure the trained AgriVision-CNN checkpoint is available in the backend configuration, then retry.'
                    : predictionError.status === 503 || predictionError.errorCode === 'service_unavailable' || predictionError.isNetworkError || predictionError.isTimeout
                      ? 'Verify that the backend server is running and try again.'
                      : [400, 413, 415, 422].includes(predictionError.status)
                        ? `Choose a valid ${supportedFormats.join(', ')} image under ${formatBytes(maxBytes)}.`
                        : 'Check your image file and backend status before trying again.'
                }
                onRetry={selectedFile ? handleAnalyze : undefined}
                retryLabel="Retry analysis"
              />
            </div>
          ) : null}
        </section>

        <section className="card" aria-label="Analysis options and photography guidance">
          <div className="card-header">
            <div>
              <h2 className="card-title">2. Analysis Options &amp; Submission</h2>
              <p className="card-subtitle">
                Runs server-side quality screening, leaf verification, and AgriVision-CNN inference.
              </p>
            </div>
          </div>

          <div
            style={{
              background: 'var(--bg-primary)',
              border: '1px solid var(--border-color)',
              borderRadius: 'var(--radius-md)',
              padding: 16,
              marginBottom: 18,
            }}
          >
            <label className="checkbox-row">
              <input
                type="checkbox"
                checked={generateExplanation}
                onChange={(e) => setGenerateExplanation(e.target.checked)}
                disabled={isSubmitting}
              />
              <span>
                <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6, fontWeight: 600 }}>
                  <Eye size={15} style={{ color: 'var(--accent-primary)' }} aria-hidden="true" />
                  Generate Grad-CAM Attention Map
                </span>
                <span
                  style={{
                    display: 'block',
                    fontSize: '0.83rem',
                    color: 'var(--text-secondary)',
                    marginTop: 4,
                    lineHeight: 1.45,
                  }}
                >
                  Produces heatmap and overlay visuals showing approximate model focus regions when a
                  prediction passes uncertainty checks.
                </span>
              </span>
            </label>
          </div>

          <button
            type="button"
            className="btn btn-primary btn-lg"
            style={{ width: '100%' }}
            disabled={!selectedFile || isSubmitting || isOptimizing}
            onClick={handleAnalyze}
          >
            <ScanSearch size={18} aria-hidden="true" />
            {isOptimizing
              ? 'Optimizing Image…'
              : isSubmitting
                ? stage === 'uploading'
                  ? `Uploading (${uploadProgress}%)…`
                  : 'Analyzing Leaf…'
                : 'Analyze Plant Leaf'}
          </button>

          <div
            style={{
              marginTop: 22,
              paddingTop: 18,
              borderTop: '1px solid var(--border-subtle)',
            }}
          >
            <h3 style={{ margin: '0 0 10px', fontSize: '0.92rem', fontWeight: 700 }}>
              Photo Checklist for Best Accuracy
            </h3>
            <ul className="guidance-list" style={{ marginTop: 0 }}>
              <li style={{ display: 'flex', alignItems: 'flex-start', gap: 8, listStyle: 'none', marginLeft: -18 }}>
                <CheckCircle2 size={15} style={{ color: 'var(--status-healthy)', flexShrink: 0, marginTop: 3 }} aria-hidden="true" />
                <span>Frame one clear plant leaf with visible spots, rust, or discoloration.</span>
              </li>
              <li style={{ display: 'flex', alignItems: 'flex-start', gap: 8, listStyle: 'none', marginLeft: -18 }}>
                <CheckCircle2 size={15} style={{ color: 'var(--status-healthy)', flexShrink: 0, marginTop: 3 }} aria-hidden="true" />
                <span>Use bright, even natural lighting without harsh glare or deep shadow.</span>
              </li>
              <li style={{ display: 'flex', alignItems: 'flex-start', gap: 8, listStyle: 'none', marginLeft: -18 }}>
                <CheckCircle2 size={15} style={{ color: 'var(--status-healthy)', flexShrink: 0, marginTop: 3 }} aria-hidden="true" />
                <span>Non-plant objects, dark shots, and low-confidence inputs are safely rejected.</span>
              </li>
            </ul>
          </div>
        </section>
      </div>
    </PageContainer>
  );
}

export default Detection;
