import { BarChart3, Gauge, Info } from 'lucide-react';
import { getVerifiedClassBenchmark, MODEL_TRANSPARENCY_SPECS } from '../../data/diseases';
import { confidenceToPercent, formatConfidence, formatMetric } from '../../utils/formatters';

export function ConfidenceDisplay({
  confidence,
  uncertainty,
  isUncertain = false,
  predictedClass = null,
}) {
  const effectiveScore =
    typeof confidence === 'number'
      ? confidence
      : typeof uncertainty?.max_probability === 'number'
        ? uncertainty.max_probability
        : null;

  const pct = confidenceToPercent(effectiveScore);
  const tier = uncertainty?.confidence_tier || (isUncertain ? 'low' : 'high');
  const barTone = isUncertain || tier === 'moderate' ? 'warning' : pct >= 80 ? '' : 'warning';
  const specs = MODEL_TRANSPARENCY_SPECS;
  const classBenchmark = getVerifiedClassBenchmark(predictedClass);

  return (
    <section className="card" aria-label="AI confidence and tested model accuracy">
      <div className="card-header">
        <div>
          <h3 className="card-title">
            <Gauge size={17} aria-hidden="true" />
            A. AI Prediction Confidence (Not Guaranteed Accuracy)
          </h3>
          <p className="card-subtitle">
            {uncertainty?.ood_detected
              ? 'Shift-invariant logit separation or species consistency fell outside the in-domain envelope (OOD). Treat candidates strictly as hypotheses.'
              : isUncertain
                ? 'Model score did not meet reliability cutoffs (low probability, narrow margin, or OOD signal).'
                : `Temperature-scaled Track B score (T = ${specs.metrics.inDomainTest.calibrationTemp}; PlantVillage ECE = ${specs.metrics.inDomainTest.eceAfterCalibration}; PlantDoc test ECE = ${specs.metrics.externalFieldPlantDoc.rawTestEceAtT}).`}
          </p>
        </div>
        <span className="tabular" style={{ fontSize: '1.35rem', fontWeight: 700 }}>
          {formatConfidence(effectiveScore)}
        </span>
      </div>

      <div
        className="progress-track"
        role="progressbar"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={Math.round(pct)}
        aria-label="Prediction confidence percentage"
        style={{ height: 10, marginBottom: 16 }}
      >
        <div className={`progress-fill ${barTone}`} style={{ width: `${pct}%` }} />
      </div>

      {uncertainty ? (
        <div
          style={{
            display: 'grid',
            gridTemplateColumns: 'repeat(auto-fit, minmax(110px, 1fr))',
            gap: 10,
            marginBottom: 18,
          }}
        >
          <div
            style={{
              background: 'var(--bg-secondary)',
              border: '1px solid var(--border-subtle)',
              borderRadius: 'var(--radius-sm)',
              padding: '10px 12px',
            }}
          >
            <div style={{ fontSize: '0.75rem', color: 'var(--text-secondary)' }}>AI Score</div>
            <div className="tabular" style={{ fontWeight: 700, fontSize: '0.96rem', marginTop: 2 }}>
              {formatConfidence(uncertainty.max_probability ?? effectiveScore)}
            </div>
          </div>
          <div
            style={{
              background: 'var(--bg-secondary)',
              border: '1px solid var(--border-subtle)',
              borderRadius: 'var(--radius-sm)',
              padding: '10px 12px',
            }}
          >
            <div style={{ fontSize: '0.75rem', color: 'var(--text-secondary)' }}>Entropy</div>
            <div className="tabular" style={{ fontWeight: 700, fontSize: '0.96rem', marginTop: 2 }}>
              {formatMetric(uncertainty.entropy, 3)}
            </div>
          </div>
          <div
            style={{
              background: 'var(--bg-secondary)',
              border: '1px solid var(--border-subtle)',
              borderRadius: 'var(--radius-sm)',
              padding: '10px 12px',
            }}
          >
            <div style={{ fontSize: '0.75rem', color: 'var(--text-secondary)' }}>Top-2 Margin</div>
            <div className="tabular" style={{ fontWeight: 700, fontSize: '0.96rem', marginTop: 2 }}>
              {formatMetric(uncertainty.margin, 3)}
            </div>
          </div>
          {typeof uncertainty.logit_gap_mean === 'number' || typeof uncertainty.max_logit === 'number' ? (
            <div
              style={{
                background: 'var(--bg-secondary)',
                border: '1px solid var(--border-subtle)',
                borderRadius: 'var(--radius-sm)',
                padding: '10px 12px',
              }}
            >
              <div style={{ fontSize: '0.75rem', color: 'var(--text-secondary)' }}>
                {typeof uncertainty.logit_gap_mean === 'number' ? 'Logit Gap' : 'Peak Logit'}
              </div>
              <div className="tabular" style={{ fontWeight: 700, fontSize: '0.96rem', marginTop: 2 }}>
                {formatMetric(
                  typeof uncertainty.logit_gap_mean === 'number'
                    ? uncertainty.logit_gap_mean
                    : uncertainty.max_logit,
                  2
                )}
              </div>
            </div>
          ) : null}
        </div>
      ) : null}

      <div
        style={{
          borderTop: '1px solid var(--border-subtle)',
          paddingTop: 14,
        }}
      >
        <h4
          style={{
            margin: '0 0 8px',
            fontSize: '0.88rem',
            fontWeight: 700,
            display: 'flex',
            alignItems: 'center',
            gap: 6,
          }}
        >
          <BarChart3 size={15} aria-hidden="true" />
          B. Independently Tested Model Accuracy
        </h4>
        <p style={{ margin: '0 0 10px', fontSize: '0.81rem', color: 'var(--text-secondary)', lineHeight: 1.45 }}>
          AI confidence measures only how strongly the model prefers one class for this photo. Actual
          historical accuracy depends strongly on whether your photo resembles lab or field conditions:
        </p>

        <dl className="kv-list" style={{ fontSize: '0.84rem' }}>
          <div className="kv-row">
            <dt className="kv-label">PlantVillage Lab Test (N = {specs.datasets.plantVillage.testCount})</dt>
            <dd className="kv-value tabular">
              {specs.metrics.inDomainTest.accuracy} Top-1 · Macro-F1 {specs.metrics.inDomainTest.macroF1}
            </dd>
          </div>
          <div className="kv-row">
            <dt className="kv-label">PlantDoc Unseen Field Test (N = {specs.metrics.externalFieldPlantDoc.rawTestCount})</dt>
            <dd className="kv-value tabular" style={{ color: 'var(--status-warning)' }}>
              {specs.metrics.externalFieldPlantDoc.rawTestAccuracy} Top-1 · {specs.metrics.externalFieldPlantDoc.rawTestTop3Accuracy} Top-3 · Macro-F1 {specs.metrics.externalFieldPlantDoc.rawTestMacroF1}
            </dd>
          </div>
          <div className="kv-row">
            <dt className="kv-label">Field Species Match &amp; ECE (Track B)</dt>
            <dd className="kv-value tabular">
              {specs.metrics.externalFieldPlantDoc.rawTestSpeciesAccuracy} species · ECE {specs.metrics.externalFieldPlantDoc.rawTestEceAtT}
            </dd>
          </div>
          {classBenchmark ? (
            <div className="kv-row">
              <dt className="kv-label">Leading Class on PlantDoc</dt>
              <dd className="kv-value tabular">
                {classBenchmark.present
                  ? `${(classBenchmark.accuracy * 100).toFixed(1)}% accuracy (F1 ${(classBenchmark.f1 * 100).toFixed(1)}%, n = ${classBenchmark.support})`
                  : 'Not represented in PlantDoc external benchmark'}
              </dd>
            </div>
          ) : null}
        </dl>

        <div className="xai-caption" style={{ marginTop: 10, display: 'flex', alignItems: 'flex-start', gap: 6 }}>
          <Info size={14} style={{ flexShrink: 0, marginTop: 2 }} aria-hidden="true" />
          <span>
            <strong>Known Limitations:</strong> Real-world field accuracy drops sharply with cluttered
            backgrounds, multiple leaves, non-uniform lighting, or plant species outside the 14 trained crops.
          </span>
        </div>
      </div>
    </section>
  );
}

export default ConfidenceDisplay;
