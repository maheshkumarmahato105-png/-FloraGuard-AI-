import { Link } from 'react-router-dom';
import {
  Camera,
  CheckCircle2,
  Eye,
  FileCheck2,
  ScanSearch,
  ShieldAlert,
  UploadCloud,
} from 'lucide-react';
import PageContainer from '../components/layout/PageContainer';

const PIPELINE_STAGES = [
  {
    step: 'Step 1',
    title: 'Provide a Single-Leaf Image',
    icon: UploadCloud,
    summary:
      'Upload a JPG, JPEG, PNG, or WEBP file (up to 10 MB) or use opt-in live camera capture on mobile or desktop.',
    details: [
      'Client-side validation verifies format and file size before upload.',
      'Best results come from sharp, evenly lit photos of one leaf against a plain background.',
    ],
  },
  {
    step: 'Step 2',
    title: 'Image Quality & Botanical Foliage Verification',
    icon: FileCheck2,
    summary:
      'Before neural inference, the FastAPI backend checks sharpness, brightness, contrast, and foliar morphology.',
    details: [
      'Blurry, pitch-dark, or overexposed photos are returned as poor_image_quality.',
      'Buildings, screens, vehicles, and non-botanical scenes are rejected as non_plant.',
    ],
  },
  {
    step: 'Step 3',
    title: 'Deterministic Preprocessing & AgriVision-CNN Inference',
    icon: ScanSearch,
    summary:
      'Validated leaf photos are aspect-ratio-letterboxed to 224 × 224 px RGB, ImageNet-normalized, and scored across 38 classes.',
    details: [
      'Logits are calibrated using Track B validation temperature scaling (T = 0.9470).',
      'Optional Grad-CAM maps highlight approximate model attention regions.',
    ],
  },
  {
    step: 'Step 4',
    title: 'Uncertainty Gate & Structured Guidance',
    icon: ShieldAlert,
    summary:
      'Confidence tiers, entropy, top-2 margin, and shift-invariant OOD logit-gap checks separate strong hits from uncertain possibilities.',
    details: [
      'Accepted predictions show species, condition, confidence, Top-3 candidates, symptoms, and prevention guidance.',
      'Low-confidence or OOD leaf scans label Top-3 candidates strictly as unconfirmed hypotheses with advisory cautions; non-plant uploads are rejected.',
    ],
  },
];

export function HowItWorks() {
  return (
    <PageContainer
      title="How FloraGuard AI Works"
      subtitle="From leaf photography to quality screening, calibrated AgriVision-CNN classification, and transparent result reporting."
      actions={
        <Link to="/detection" className="btn btn-primary">
          <ScanSearch size={16} aria-hidden="true" />
          <span>Start a Leaf Scan</span>
        </Link>
      }
    >
      <div className="equal-two-col">
        {PIPELINE_STAGES.map(({ step, title, icon: Icon, summary, details }) => (
          <section key={step} className="card">
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 12 }}>
              <span className="badge badge-sage">{step}</span>
              <Icon size={20} style={{ color: 'var(--color-secondary)' }} aria-hidden="true" />
            </div>
            <h2 style={{ fontSize: '1.12rem', fontWeight: 700, margin: '0 0 8px' }}>{title}</h2>
            <p style={{ margin: '0 0 12px', fontSize: '0.92rem', color: 'var(--text-secondary)', lineHeight: 1.6 }}>
              {summary}
            </p>
            <ul className="guidance-list" style={{ marginTop: 0 }}>
              {details.map((line) => (
                <li key={line}>{line}</li>
              ))}
            </ul>
          </section>
        ))}
      </div>

      <section className="card" style={{ marginTop: 8 }}>
        <div className="card-header">
          <div>
            <h2 className="card-title">
              <Camera size={18} aria-hidden="true" />
              Photography Tips for Reliable Screening
            </h2>
            <p className="card-subtitle">Simple habits that reduce blurry or ambiguous rejections.</p>
          </div>
        </div>

        <div className="three-col-grid">
          <div style={{ background: 'var(--bg-primary)', border: '1px solid var(--border-subtle)', borderRadius: 'var(--radius-md)', padding: 16 }}>
            <div style={{ fontWeight: 700, fontSize: '0.92rem', marginBottom: 6, display: 'flex', alignItems: 'center', gap: 6 }}>
              <CheckCircle2 size={15} style={{ color: 'var(--status-healthy)' }} aria-hidden="true" />
              Single Leaf Framing
            </div>
            <p style={{ margin: 0, fontSize: '0.86rem', color: 'var(--text-secondary)', lineHeight: 1.55 }}>
              Fill most of the frame with one representative leaf rather than a distant view of an entire row or canopy.
            </p>
          </div>
          <div style={{ background: 'var(--bg-primary)', border: '1px solid var(--border-subtle)', borderRadius: 'var(--radius-md)', padding: 16 }}>
            <div style={{ fontWeight: 700, fontSize: '0.92rem', marginBottom: 6, display: 'flex', alignItems: 'center', gap: 6 }}>
              <CheckCircle2 size={15} style={{ color: 'var(--status-healthy)' }} aria-hidden="true" />
              Even Natural Light
            </div>
            <p style={{ margin: 0, fontSize: '0.86rem', color: 'var(--text-secondary)', lineHeight: 1.55 }}>
              Avoid harsh midday glare, strong color tints, or deep shadows across lesions or leaf margins.
            </p>
          </div>
          <div style={{ background: 'var(--bg-primary)', border: '1px solid var(--border-subtle)', borderRadius: 'var(--radius-md)', padding: 16 }}>
            <div style={{ fontWeight: 700, fontSize: '0.92rem', marginBottom: 6, display: 'flex', alignItems: 'center', gap: 6 }}>
              <Eye size={15} style={{ color: 'var(--color-secondary)' }} aria-hidden="true" />
              Sharp Symptom Focus
            </div>
            <p style={{ margin: 0, fontSize: '0.86rem', color: 'var(--text-secondary)', lineHeight: 1.55 }}>
              Tap to focus on spots, rust pustules, or powdery patches before capturing so lesion borders stay crisp.
            </p>
          </div>
        </div>
      </section>
    </PageContainer>
  );
}

export default HowItWorks;
