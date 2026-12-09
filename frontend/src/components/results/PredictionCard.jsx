import { Link } from 'react-router-dom';
import { AlertTriangle, Camera, CheckCircle2, Cpu, ShieldAlert, XCircle } from 'lucide-react';
import { formatClassLabel, formatConfidence, formatTimestamp } from '../../utils/formatters';
import StatusIndicator from '../common/StatusIndicator';

function getRejectionCopy(status) {
  switch (status) {
    case 'non_plant':
      return {
        title: 'Non-Plant Image Detected — Analysis Stopped',
        badge: 'Non-Plant Input',
        tone: 'danger',
        fallbackMsg:
          'The uploaded image does not appear to contain a recognizable plant leaf.',
        nextSteps: [
          'Upload a close-up photograph of an actual plant leaf with visible blade and margins.',
          'Avoid screenshots, buildings, soil-only views, or non-botanical objects.',
        ],
      };
    case 'poor_image_quality':
    case 'poor_quality':
      return {
        title: 'Poor Image Quality — Retake Recommended',
        badge: 'Quality Rejection',
        tone: 'warning',
        fallbackMsg:
          'The uploaded photograph is too blurry, dark, overexposed, or low in contrast for reliable inspection.',
        nextSteps: [
          'Hold the camera steady and tap to focus directly on the leaf surface.',
          'Take the photo in bright, even natural light without harsh shadows or flash washout.',
        ],
      };
    case 'unsupported_plant':
      return {
        title: 'Unsupported Plant Species',
        badge: 'Unsupported Plant',
        tone: 'warning',
        fallbackMsg:
          'This plant species could not be matched reliably to the 14 crops supported by AgriVision-CNN.',
        nextSteps: [
          'Review the 38 supported crop and disease classes in the Disease Library.',
          'Consult a local agricultural extension service for crops outside the supported list.',
        ],
      };
    case 'leaf_verification_unavailable':
      return {
        title: 'Leaf Verification Unavailable',
        badge: 'Unverified Leaf',
        tone: 'warning',
        fallbackMsg:
          'Foliage verification could not confirm that the uploaded image shows a suitable plant leaf.',
        nextSteps: [
          'Frame a single leaf closer to the camera so the leaf blade fills most of the view.',
          'Use a plain, uncluttered background behind the leaf.',
        ],
      };
    default:
      return {
        title: 'Uncertain Prediction — Manual Review Recommended',
        badge: 'Uncertain (Rejected)',
        tone: 'warning',
        fallbackMsg:
          'The AI model could not make a reliable diagnosis for this image. No unverified disease diagnosis or treatment guidance is displayed.',
        nextSteps: [
          'Capture a sharper, well-lit close-up photo of a single leaf against a clean background, or consult a qualified agricultural extension specialist.',
        ],
      };
  }
}

const HARD_REJECT_STATUSES = new Set([
  'non_plant',
  'poor_image_quality',
  'poor_quality',
  'leaf_verification_unavailable',
  'unsupported_plant',
]);

export function PredictionCard({ result }) {
  if (!result) return null;

  const status = result.status;
  const pred = result.prediction || null;
  const uncertainty = result.uncertainty || {};
  const isUncertain = Boolean(status === 'uncertain' || uncertainty.is_uncertain);
  const isHardRejected = Boolean(HARD_REJECT_STATUSES.has(status) || (!pred && isUncertain));

  if (isHardRejected) {
    const copy = getRejectionCopy(status);
    const reasons = uncertainty.rejection_reasons?.length
      ? uncertainty.rejection_reasons
      : result.rejection_reason
        ? [result.rejection_reason]
        : [];

    return (
      <section
        className={`card prediction-hero-card ${copy.tone === 'danger' ? 'diseased' : 'uncertain'}`}
        aria-label="Prediction rejection notice"
      >
        <div className={`alert alert-${copy.tone}`} role="alert">
          {copy.tone === 'danger' ? (
            <XCircle size={22} className="alert-icon" aria-hidden="true" />
          ) : (
            <AlertTriangle size={22} className="alert-icon" aria-hidden="true" />
          )}
          <div className="alert-body">
            <div style={{ marginBottom: 6 }}>
              <StatusIndicator label={copy.badge} tone={copy.tone} />
            </div>
            <h1 className="alert-title" style={{ fontSize: '1.25rem', marginTop: 4 }}>
              {copy.title}
            </h1>
            <p className="alert-text" style={{ marginTop: 6 }}>
              {result.message || copy.fallbackMsg}
            </p>

            <div style={{ marginTop: 12 }}>
              <div style={{ fontSize: '0.84rem', fontWeight: 700, color: 'var(--text-main)' }}>
                Recommended next steps:
              </div>
              <ul className="guidance-list" style={{ marginTop: 4 }}>
                {copy.nextSteps.map((step, i) => (
                  <li key={i}>{step}</li>
                ))}
              </ul>
            </div>

            {reasons.length > 0 ? (
              <div style={{ marginTop: 12 }}>
                <div style={{ fontSize: '0.82rem', fontWeight: 700, color: 'var(--text-main)' }}>
                  Checks triggered:
                </div>
                <ul className="guidance-list" style={{ marginTop: 4 }}>
                  {reasons.map((reason, idx) => (
                    <li key={idx}>{reason}</li>
                  ))}
                </ul>
              </div>
            ) : null}

            {status === 'unsupported_plant' ? (
              <div style={{ marginTop: 12 }}>
                <Link to="/diseases" className="btn btn-secondary btn-sm">
                  View Supported Crops
                </Link>
              </div>
            ) : null}
          </div>
        </div>

        <dl className="kv-list" style={{ marginTop: 18 }}>
          <div className="kv-row">
            <dt className="kv-label">Prediction Status</dt>
            <dd className="kv-value">
              <StatusIndicator label={copy.badge} tone={copy.tone} />
            </dd>
          </div>
          <div className="kv-row">
            <dt className="kv-label">Analyzed At</dt>
            <dd className="kv-value">{formatTimestamp(result.created_at)}</dd>
          </div>
          <div className="kv-row">
            <dt className="kv-label">Model</dt>
            <dd className="kv-value">{result.model_name || '—'}</dd>
          </div>
          {result.inference_device ? (
            <div className="kv-row">
              <dt className="kv-label">Inference Device</dt>
              <dd className="kv-value mono">{result.inference_device}</dd>
            </div>
          ) : null}
        </dl>

        <div style={{ marginTop: 18, display: 'flex', flexWrap: 'wrap', gap: 10 }} className="no-print">
          <Link to="/detection" className="btn btn-primary">
            <Camera size={16} aria-hidden="true" />
            Try Another Image
          </Link>
        </div>
      </section>
    );
  }

  const isHealthy = Boolean(pred.is_healthy || status === 'healthy');
  const displayTitle =
    pred.display_name || formatClassLabel(pred.class_name || result.predicted_class);
  const plantName = pred.plant_name || (displayTitle.includes('—') ? displayTitle.split('—')[0].trim() : null);
  const diseaseName = pred.disease_name || (displayTitle.includes('—') ? displayTitle.split('—')[1].trim() : null);

  const tier = uncertainty.confidence_tier || (isUncertain ? 'low' : 'high');
  const isOodOrMismatch = Boolean(
    tier === 'ood_unreliable' || uncertainty.ood_detected || (isUncertain && uncertainty.species_consistent === false)
  );
  const isModerate = !isUncertain && tier === 'moderate';

  let badgeLabel = isHealthy ? 'Healthy Plant' : 'Disease Detected';
  let badgeTone = isHealthy ? 'healthy' : 'danger';
  let cardVariant = isHealthy ? 'healthy' : 'diseased';

  if (isOodOrMismatch) {
    badgeLabel = 'Unreliable Possibility (OOD / Uncertain)';
    badgeTone = 'warning';
    cardVariant = 'uncertain';
  } else if (isUncertain) {
    badgeLabel = 'Low Confidence (Uncertain)';
    badgeTone = 'warning';
    cardVariant = 'uncertain';
  } else if (isModerate) {
    badgeLabel = isHealthy ? 'Healthy (Moderate Confidence)' : 'Moderate Confidence';
    badgeTone = 'warning';
    cardVariant = 'uncertain';
  }

  const reasons = uncertainty.rejection_reasons?.length ? uncertainty.rejection_reasons : [];

  return (
    <section
      className={`card prediction-hero-card ${cardVariant}`}
      aria-label="Prediction summary"
    >
      <div className="card-header" style={{ alignItems: 'flex-start' }}>
        <div>
          <div style={{ marginBottom: 8 }}>
            <StatusIndicator label={badgeLabel} tone={badgeTone} />
          </div>
          <h1 className="page-title" style={{ fontSize: 'clamp(1.35rem, 2.3vw, 1.75rem)', marginBottom: 4 }}>
            {displayTitle}
          </h1>
          {(plantName || diseaseName) ? (
            <p className="card-subtitle">
              {plantName
                ? uncertainty.species_consistent === false
                  ? `Leading species guess (unconfirmed): ${plantName}`
                  : `Plant species: ${plantName}`
                : ''}
              {plantName && diseaseName ? ' · ' : ''}
              {diseaseName
                ? isUncertain
                  ? `Leading condition hypothesis: ${diseaseName}`
                  : `Condition: ${diseaseName}`
                : ''}
            </p>
          ) : null}
        </div>

        <span
          className="stat-icon"
          style={{
            width: 44,
            height: 44,
            background:
              isUncertain || isModerate
                ? 'var(--status-warning-bg)'
                : isHealthy
                  ? 'var(--status-healthy-bg)'
                  : 'var(--status-danger-bg)',
            border: `1px solid ${
              isUncertain || isModerate
                ? 'var(--status-warning-border)'
                : isHealthy
                  ? 'var(--status-healthy-border)'
                  : 'var(--status-danger-border)'
            }`,
            color:
              isUncertain || isModerate
                ? 'var(--status-warning)'
                : isHealthy
                  ? 'var(--status-healthy)'
                  : 'var(--status-danger)',
          }}
          aria-hidden="true"
        >
          {isUncertain || isModerate ? (
            <AlertTriangle size={22} />
          ) : isHealthy ? (
            <CheckCircle2 size={22} />
          ) : (
            <ShieldAlert size={22} />
          )}
        </span>
      </div>

      {isUncertain ? (
        <div className="alert alert-warning" role="alert" style={{ marginTop: 12 }}>
          <AlertTriangle size={18} className="alert-icon" aria-hidden="true" />
          <div className="alert-body">
            <p className="alert-title">
              {isOodOrMismatch
                ? 'Unreliable Possibilities — Do Not Treat as Confirmed Diagnosis'
                : 'Low-Confidence Candidates — Verify Visual Symptoms'}
            </p>
            <p className="alert-text">
              {result.message ||
                'The AI model had low certainty on this image. Inspect the top 3 candidates and verify symptoms before acting.'}
            </p>
            {reasons.length > 0 ? (
              <ul className="guidance-list" style={{ marginTop: 6 }}>
                {reasons.map((reason, idx) => (
                  <li key={idx}>{reason}</li>
                ))}
              </ul>
            ) : null}
          </div>
        </div>
      ) : isModerate ? (
        <div className="alert alert-warning" role="note" style={{ marginTop: 12 }}>
          <AlertTriangle size={18} className="alert-icon" aria-hidden="true" />
          <div className="alert-body">
            <p className="alert-title">Moderate Confidence</p>
            <p className="alert-text">
              {result.message ||
                'Passed reliability checks with moderate confidence. Compare the top 3 predictions and physical symptoms carefully.'}
            </p>
          </div>
        </div>
      ) : null}

      <dl className="kv-list" style={{ marginTop: 14 }}>
        <div className="kv-row">
          <dt className="kv-label">AI Confidence Score (Not Accuracy)</dt>
          <dd className="kv-value tabular" style={{ color: 'var(--accent-primary)', fontSize: '1.05rem' }}>
            {formatConfidence(pred.confidence)}
          </dd>
        </div>
        <div className="kv-row">
          <dt className="kv-label">Screening Status</dt>
          <dd className="kv-value">
            {isOodOrMismatch
              ? 'Unreliable Possibility (Out-of-Domain / Species Uncertain)'
              : isUncertain
                ? 'Uncertain Leading Candidate'
                : isHealthy
                  ? isModerate
                    ? 'Likely Healthy Foliage (Moderate Confidence)'
                    : 'Healthy Foliage'
                  : isModerate
                    ? 'Possible Disease (Moderate Confidence)'
                    : 'Possible Disease Identified'}
          </dd>
        </div>
        <div className="kv-row">
          <dt className="kv-label">Analyzed At</dt>
          <dd className="kv-value">{formatTimestamp(result.created_at)}</dd>
        </div>
        <div className="kv-row">
          <dt className="kv-label">Model Architecture</dt>
          <dd className="kv-value" style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
            <Cpu size={14} aria-hidden="true" />
            {result.model_name || '—'}
          </dd>
        </div>
        {result.checkpoint_id ? (
          <div className="kv-row">
            <dt className="kv-label">Checkpoint ID</dt>
            <dd className="kv-value mono" style={{ fontSize: '0.82rem' }}>
              {result.checkpoint_id}
            </dd>
          </div>
        ) : null}
        {result.inference_device ? (
          <div className="kv-row">
            <dt className="kv-label">Inference Device</dt>
            <dd className="kv-value mono" style={{ fontSize: '0.82rem' }}>
              {result.inference_device}
            </dd>
          </div>
        ) : null}
      </dl>

      <div style={{ marginTop: 16, display: 'flex', flexWrap: 'wrap', gap: 10 }} className="no-print">
        <Link to="/detection" className="btn btn-secondary btn-sm">
          <Camera size={15} aria-hidden="true" />
          Try Another Image
        </Link>
      </div>
    </section>
  );
}

export default PredictionCard;
