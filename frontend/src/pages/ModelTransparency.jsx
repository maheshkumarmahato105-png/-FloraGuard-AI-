import { Link } from 'react-router-dom';
import { AlertTriangle, Cpu, Database, Gauge, ShieldCheck } from 'lucide-react';
import PageContainer from '../components/layout/PageContainer';
import StatusIndicator from '../components/common/StatusIndicator';
import { MODEL_TRANSPARENCY_SPECS } from '../data/diseases';

export function ModelTransparency({ healthState }) {
  const { health, systemInfo } = healthState || {};
  const specs = MODEL_TRANSPARENCY_SPECS;

  return (
    <PageContainer
      title="Model Transparency"
      subtitle="Verified architecture specifications, dataset splits, evaluation metrics, uncertainty rejection thresholds, and known field limitations."
      actions={
        <Link to="/detection" className="btn btn-primary btn-sm">
          Run Leaf Analysis
        </Link>
      }
    >
      <div className="alert alert-warning" role="note" style={{ marginBottom: 24 }}>
        <AlertTriangle size={20} className="alert-icon" aria-hidden="true" />
        <div className="alert-body">
          <p className="alert-title">Laboratory Accuracy Does Not Guarantee Real-World Field Performance</p>
          <p className="alert-text">
            AgriVision-CNN (Track B field-adapted) achieved <strong>{specs.metrics.inDomainTest.accuracy}</strong>{' '}
            Top-1 (<strong>{specs.metrics.inDomainTest.top3Accuracy}</strong> Top-3) on held-out PlantVillage
            laboratory test images, and <strong>{specs.metrics.externalFieldPlantDoc.rawTestAccuracy}</strong> Top-1
            (<strong>{specs.metrics.externalFieldPlantDoc.rawTestTop3Accuracy}</strong> Top-3) on uncontrolled
            held-out PlantDoc field photographs (N = {specs.metrics.externalFieldPlantDoc.rawTestCount}). Use
            results strictly as screening decision support alongside qualified agronomic evaluation.
          </p>
        </div>
      </div>

      <div className="equal-two-col">
        <section className="card" aria-label="Architecture and model specifications">
          <div className="card-header">
            <div>
              <h2 className="card-title">
                <Cpu size={18} aria-hidden="true" />
                Architecture &amp; Runtime Specification
              </h2>
              <p className="card-subtitle">Custom PyTorch convolutional architecture with Squeeze-and-Excitation attention.</p>
            </div>
          </div>

          <dl className="kv-list">
            <div className="kv-row">
              <dt className="kv-label">Model Architecture</dt>
              <dd className="kv-value">{specs.architecture}</dd>
            </div>
            <div className="kv-row">
              <dt className="kv-label">Checkpoint Version</dt>
              <dd className="kv-value mono">{specs.checkpointVersion}</dd>
            </div>
            <div className="kv-row">
              <dt className="kv-label">Trainable Parameters</dt>
              <dd className="kv-value tabular">{specs.totalParameters} ({specs.modelSizeFp32})</dd>
            </div>
            <div className="kv-row">
              <dt className="kv-label">Supported Classes</dt>
              <dd className="kv-value tabular">{specs.numClasses} classes across {specs.numSpecies} crops</dd>
            </div>
            <div className="kv-row">
              <dt className="kv-label">Input Requirements</dt>
              <dd className="kv-value">{specs.supportedFormats.join(', ')} · max {specs.maxUploadSize} · min {specs.minDimension}</dd>
            </div>
            <div className="kv-row">
              <dt className="kv-label">Preprocessing</dt>
              <dd className="kv-value">{specs.inputResolution}</dd>
            </div>
            {health ? (
              <div className="kv-row">
                <dt className="kv-label">Live Backend Status</dt>
                <dd className="kv-value">
                  <StatusIndicator
                    label={health.model_ready ? `Loaded (${systemInfo?.device_type || health.inference_device})` : 'Checkpoint Not Loaded'}
                    tone={health.model_ready ? 'healthy' : 'warning'}
                  />
                </dd>
              </div>
            ) : null}
          </dl>
        </section>

        <section className="card" aria-label="Training and evaluation datasets">
          <div className="card-header">
            <div>
              <h2 className="card-title">
                <Database size={18} aria-hidden="true" />
                Training &amp; Evaluation Datasets
              </h2>
              <p className="card-subtitle">Leak-free duplicate-grouped splits with isolated external validation.</p>
            </div>
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
            <div style={{ background: 'var(--bg-primary)', border: '1px solid var(--border-subtle)', borderRadius: 'var(--radius-md)', padding: 14 }}>
              <div style={{ fontWeight: 700, fontSize: '0.93rem', marginBottom: 4 }}>
                {specs.datasets.plantVillage.name}
              </div>
              <p style={{ margin: '0 0 8px', fontSize: '0.85rem', color: 'var(--text-secondary)', lineHeight: 1.5 }}>
                {specs.datasets.plantVillage.notes}
              </p>
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 12, fontSize: '0.82rem' }} className="tabular">
                <span>Train: <strong>{specs.datasets.plantVillage.trainCount}</strong></span>
                <span>Validation: <strong>{specs.datasets.plantVillage.valCount}</strong></span>
                <span>Held-Out Test: <strong>{specs.datasets.plantVillage.testCount}</strong></span>
              </div>
            </div>

            <div style={{ background: 'var(--bg-primary)', border: '1px solid var(--border-subtle)', borderRadius: 'var(--radius-md)', padding: 14 }}>
              <div style={{ fontWeight: 700, fontSize: '0.93rem', marginBottom: 4 }}>
                {specs.datasets.plantDoc.name}
              </div>
              <p style={{ margin: '0 0 8px', fontSize: '0.85rem', color: 'var(--text-secondary)', lineHeight: 1.5 }}>
                {specs.datasets.plantDoc.notes}
              </p>
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 12, fontSize: '0.82rem' }} className="tabular">
                <span>Images: <strong>{specs.datasets.plantDoc.totalCount}</strong></span>
                <span>Mapped Classes: <strong>{specs.datasets.plantDoc.mappedClasses} / 38</strong></span>
                <span>Train Overlap: <strong>{specs.datasets.plantDoc.overlapWithTrain}</strong></span>
              </div>
            </div>
          </div>
        </section>
      </div>

      <div className="equal-two-col">
        <section className="card" aria-label="Measured evaluation metrics">
          <div className="card-header">
            <div>
              <h2 className="card-title">
                <Gauge size={18} aria-hidden="true" />
                Measured Evaluation Metrics (Phase 5)
              </h2>
              <p className="card-subtitle">Reported strictly from Phase 5 evaluation without synthetic inflation.</p>
            </div>
          </div>

          <dl className="kv-list">
            <div className="kv-row">
              <dt className="kv-label">PlantVillage Test Accuracy (Top-1 / Top-3)</dt>
              <dd className="kv-value tabular" style={{ color: 'var(--status-healthy)' }}>
                {specs.metrics.inDomainTest.accuracy} / {specs.metrics.inDomainTest.top3Accuracy}
              </dd>
            </div>
            <div className="kv-row">
              <dt className="kv-label">PlantVillage Macro-F1 / MCC</dt>
              <dd className="kv-value tabular">
                {specs.metrics.inDomainTest.macroF1} / {specs.metrics.inDomainTest.mcc}
              </dd>
            </div>
            <div className="kv-row">
              <dt className="kv-label">Validation-Fitted Temperature / Test ECE (Lab vs. Field)</dt>
              <dd className="kv-value tabular">
                T = {specs.metrics.inDomainTest.calibrationTemp} · PV ECE = {specs.metrics.inDomainTest.eceAfterCalibration} · PlantDoc ECE = {specs.metrics.externalFieldPlantDoc.rawTestEceAtT}
              </dd>
            </div>
            <div className="kv-row">
              <dt className="kv-label">PlantDoc Held-Out Field Test (N = {specs.metrics.externalFieldPlantDoc.rawTestCount})</dt>
              <dd className="kv-value tabular" style={{ color: 'var(--status-warning)' }}>
                {specs.metrics.externalFieldPlantDoc.rawTestAccuracy} Top-1 · {specs.metrics.externalFieldPlantDoc.rawTestTop3Accuracy} Top-3 / Macro-F1 {specs.metrics.externalFieldPlantDoc.macroF1}
              </dd>
            </div>
            <div className="kv-row">
              <dt className="kv-label">Measured Latency (CPU / GPU FP32 bs=1)</dt>
              <dd className="kv-value tabular">
                {specs.metrics.hardwareLatency.cpuMs} / {specs.metrics.hardwareLatency.gpuFp32Ms}
              </dd>
            </div>
          </dl>
        </section>

        <section className="card" aria-label="Confidence handling and uncertainty rejection">
          <div className="card-header">
            <div>
              <h2 className="card-title">
                <ShieldCheck size={18} aria-hidden="true" />
                Confidence Handling &amp; Rejection Policy
              </h2>
              <p className="card-subtitle">Active safety gates distinguishing High, Moderate, Low, and OOD possibilities.</p>
            </div>
          </div>

          <dl className="kv-list">
            <div className="kv-row">
              <dt className="kv-label">High-Confidence Tier</dt>
              <dd className="kv-value tabular">{specs.uncertaintyThresholds.highConfidence}</dd>
            </div>
            <div className="kv-row">
              <dt className="kv-label">Moderate-Confidence Floor</dt>
              <dd className="kv-value tabular">{specs.uncertaintyThresholds.minConfidence}</dd>
            </div>
            <div className="kv-row">
              <dt className="kv-label">Maximum Predictive Entropy</dt>
              <dd className="kv-value tabular">{specs.uncertaintyThresholds.maxEntropy}</dd>
            </div>
            <div className="kv-row">
              <dt className="kv-label">Minimum Top-2 Margin</dt>
              <dd className="kv-value tabular">{specs.uncertaintyThresholds.minTop2Margin}</dd>
            </div>
            <div className="kv-row">
              <dt className="kv-label">Shift-Invariant OOD Gate</dt>
              <dd className="kv-value tabular">
                Gap ≥ {specs.uncertaintyThresholds.minLogitGapMean} · Mixed-Species Floor {specs.uncertaintyThresholds.speciesMismatchMaxProb}
              </dd>
            </div>
          </dl>

          <div className="xai-caption" style={{ marginTop: 14 }}>
            <strong>Known Limitations:</strong> Sensitivity to warm/cool lighting tints (`72%–80%`
            under synthetic color shifts), clutter in wide-field shots, and 10 of 38 classes lacking
            external PlantDoc field samples. Unsupported plant species are not independently classified
            and may be flagged as uncertain or rejected by foliage checks.
          </div>
        </section>
      </div>
    </PageContainer>
  );
}

export default ModelTransparency;
