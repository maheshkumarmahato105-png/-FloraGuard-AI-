import { Link } from 'react-router-dom';
import {
  AlertTriangle,
  ArrowRight,
  BookOpen,
  CheckCircle2,
  Eye,
  FileSearch,
  Leaf,
  ScanSearch,
  ShieldAlert,
  ShieldCheck,
  UploadCloud,
} from 'lucide-react';
import { DISEASE_CATALOG, MODEL_TRANSPARENCY_SPECS, SUPPORTED_SPECIES } from '../data/diseases';

const HERO_SAMPLES = [
  {
    src: '/assets/images/healthy_leaf.png',
    title: 'Healthy Foliage',
    species: 'Tomato Reference',
    badge: 'Healthy',
    tone: 'healthy',
  },
  {
    src: '/assets/images/tomato_early_blight.png',
    title: 'Early Blight',
    species: 'Tomato (Alternaria solani)',
    badge: 'Fungal',
    tone: 'danger',
  },
  {
    src: '/assets/images/corn_rust.png',
    title: 'Common Rust',
    species: 'Corn (Puccinia sorghi)',
    badge: 'Fungal',
    tone: 'danger',
  },
  {
    src: '/assets/images/potato_late_blight.png',
    title: 'Late Blight',
    species: 'Potato (P. infestans)',
    badge: 'Oomycete',
    tone: 'danger',
  },
];

const WORKFLOW_STEPS = [
  {
    step: '01',
    title: 'Upload or Capture a Leaf',
    desc: 'Submit a clear, well-lit photograph of a single plant leaf in JPG, PNG, or WEBP format (up to 10 MB).',
    icon: UploadCloud,
  },
  {
    step: '02',
    title: 'Quality & Leaf Screening',
    desc: 'Before classification runs, the backend checks sharpness, lighting, and botanical leaf presence to reject blurry or non-plant photos.',
    icon: FileSearch,
  },
  {
    step: '03',
    title: 'AgriVision-CNN & Uncertainty Gate',
    desc: 'The 38-class model computes calibrated probabilities, Shannon entropy, and top-2 margin—flagging ambiguous inputs as uncertain.',
    icon: ShieldCheck,
  },
  {
    step: '04',
    title: 'Symptoms & Practical Guidance',
    desc: 'Review the species, condition, optional Grad-CAM attention map, symptoms, prevention, and recommended next steps.',
    icon: BookOpen,
  },
];

const PLATFORM_FEATURES = [
  {
    title: '38-Class Leaf Taxonomy',
    desc: 'Covers 14 common fruit, vegetable, and field crops—spanning both disease identification and healthy foliage verification.',
    icon: Leaf,
  },
  {
    title: 'Pre-Inference Quality Gate',
    desc: 'Automatically catches dark, washed-out, blurry, or non-plant images so unrelated photos are never mislabeled as a crop disease.',
    icon: ShieldAlert,
  },
  {
    title: 'Honest Uncertainty Rejection',
    desc: 'Uses calibrated confidence tiers, entropy, top-2 margin, and shift-invariant logit-gap checks to flag uncertain or out-of-domain leaves.',
    icon: AlertTriangle,
  },
  {
    title: 'Grad-CAM Visual Attention',
    desc: 'Optionally inspect approximate model focus regions over the preprocessed leaf alongside clear scientific caveats.',
    icon: Eye,
  },
  {
    title: 'Actionable Crop Care Guidance',
    desc: 'Structured symptoms, cultural prevention practices, and safe extension-aligned management steps tailored to each supported class.',
    icon: CheckCircle2,
  },
  {
    title: 'Printable Records & History',
    desc: 'Revisit prior scans from the database, filter past records, and print clean A4 diagnostic summaries.',
    icon: ScanSearch,
  },
];

const FAQ_ITEMS = [
  {
    q: 'What kind of photograph works best for detection?',
    a: 'Use a sharp, evenly lit close-up photograph of a single plant leaf with the affected area clearly visible. Avoid heavy shadows, motion blur, dark rooms, or wide shots showing lots of soil and sky.',
  },
  {
    q: 'Why does FloraGuard AI sometimes return "Uncertain" instead of a disease name?',
    a: 'If top probability, predictive entropy, top-2 margin, or feature activation fall outside calibrated safety limits, the system refuses to guess. This protects growers from acting on low-confidence predictions.',
  },
  {
    q: 'Does a high PlantVillage test score mean 97% accuracy on outdoor farm photos?',
    a: 'No. In our external PlantDoc held-out field evaluation (N = 236), Top-1 accuracy dropped from 97.14% (controlled lab backgrounds) to 29.66% (63.14% Top-3 coverage, 45.34% species match). Always treat outputs as screening support and confirm with local agricultural extension specialists.',
  },
  {
    q: 'Is the Grad-CAM overlay an exact pixel-level lesion mask?',
    a: 'No. Grad-CAM highlights approximate regions of the image that influenced AgriVision-CNN’s prediction. It is an interpretability aid, not a verified disease segmentation boundary.',
  },
];

export function Home({ healthState }) {
  const { health, loading: healthLoading } = healthState || {};
  const diseaseCount = DISEASE_CATALOG.filter((d) => !d.isHealthy).length;
  const healthyCount = DISEASE_CATALOG.filter((d) => d.isHealthy).length;

  return (
    <main id="main-content">
      {/* Live operational banner only when backend is degraded or offline */}
      {!healthLoading && health && !health.model_ready ? (
        <div className="container" style={{ paddingTop: 20 }}>
          <div className="alert alert-warning" role="status">
            <AlertTriangle size={18} className="alert-icon" aria-hidden="true" />
            <div className="alert-body">
              <p className="alert-title">Inference checkpoint not loaded on backend</p>
              <p className="alert-text">
                {health.model_status_detail ||
                  'You can still browse the 38-class Disease Library and Model Transparency documentation while the inference service initializes.'}
              </p>
            </div>
          </div>
        </div>
      ) : null}

      {/* 1. HERO SECTION */}
      <section className="hero-shell">
        <div className="container">
          <div className="hero-grid">
            <div>
              <div className="eyebrow-pill">
                <Leaf size={14} aria-hidden="true" />
                <span>AgriVision-CNN · {DISEASE_CATALOG.length} Supported Leaf Classes</span>
              </div>

              <h1 className="landing-hero-title">
                Healthy Plants Start With Early Detection.
              </h1>

              <p className="landing-hero-subtitle">
                Analyze plant leaf images with AI to identify potential diseases, understand
                symptoms, and explore practical treatment guidance.
              </p>

              <div className="hero-cta-row">
                <Link to="/detection" className="btn btn-primary btn-lg">
                  <ScanSearch size={18} aria-hidden="true" />
                  <span>Detect Plant Disease</span>
                </Link>
                <Link to="/diseases" className="btn btn-secondary btn-lg">
                  <BookOpen size={18} aria-hidden="true" />
                  <span>Explore Diseases</span>
                </Link>
              </div>

              <div style={{ display: 'flex', flexWrap: 'wrap', gap: '12px 24px', fontSize: '0.86rem', color: 'var(--text-secondary)' }}>
                <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                  <CheckCircle2 size={15} style={{ color: 'var(--status-healthy)' }} aria-hidden="true" />
                  {SUPPORTED_SPECIES.length} Crop Species
                </span>
                <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                  <CheckCircle2 size={15} style={{ color: 'var(--status-healthy)' }} aria-hidden="true" />
                  Built-in Quality &amp; Uncertainty Checks
                </span>
                <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                  <CheckCircle2 size={15} style={{ color: 'var(--status-healthy)' }} aria-hidden="true" />
                  Grad-CAM Attention Maps
                </span>
              </div>
            </div>

            <div className="hero-visual-frame" aria-label="Representative crop leaf reference photographs">
              <div className="hero-photo-grid">
                {HERO_SAMPLES.map((sample) => (
                  <div key={sample.title} className="hero-photo-tile">
                    <img src={sample.src} alt={`${sample.species} — ${sample.title}`} />
                    <div className="hero-photo-caption">
                      <span>{sample.title}</span>
                      <span style={{ opacity: 0.85 }}>{sample.badge}</span>
                    </div>
                  </div>
                ))}
              </div>
              <p style={{ margin: '10px 4px 2px', fontSize: '0.78rem', color: 'var(--text-muted)', textAlign: 'center' }}>
                Reference leaf examples across supported crops. Screening results are decision-support estimates, not a guaranteed clinical diagnosis.
              </p>
            </div>
          </div>
        </div>
      </section>

      {/* 2. HOW IT WORKS */}
      <section id="how-it-works" className="landing-section landing-section-alt">
        <div className="container">
          <div className="section-header">
            <div className="section-kicker">Workflow</div>
            <h2 className="section-title">How FloraGuard AI Analyzes a Leaf</h2>
            <p className="section-desc">
              Every uploaded photograph passes through image validation, botanical foliage screening,
              calibrated neural classification, and uncertainty checks before a result is shown.
            </p>
          </div>

          <div className="stats-grid" style={{ marginBottom: 0 }}>
            {WORKFLOW_STEPS.map(({ step, title, desc, icon: Icon }) => (
              <article key={step} className="card step-card">
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                  <span className="step-number">{step}</span>
                  <Icon size={20} style={{ color: 'var(--color-secondary)' }} aria-hidden="true" />
                </div>
                <h3 style={{ fontSize: '1.02rem', fontWeight: 700, margin: '4px 0 0' }}>{title}</h3>
                <p style={{ margin: 0, fontSize: '0.88rem', color: 'var(--text-secondary)', lineHeight: 1.55 }}>
                  {desc}
                </p>
              </article>
            ))}
          </div>
        </div>
      </section>

      {/* 3. PRODUCT FEATURES */}
      <section className="landing-section">
        <div className="container">
          <div className="section-header">
            <div className="section-kicker">Capabilities</div>
            <h2 className="section-title">Designed for Careful Field &amp; Garden Screening</h2>
            <p className="section-desc">
              Built to help farmers, home gardeners, agricultural students, and extension teams spot
              symptoms early while clearly communicating confidence and model limits.
            </p>
          </div>

          <div className="three-col-grid">
            {PLATFORM_FEATURES.map(({ title, desc, icon: Icon }) => (
              <article key={title} className="card">
                <div
                  style={{
                    width: 40,
                    height: 40,
                    borderRadius: 'var(--radius-sm)',
                    background: 'var(--accent-subtle)',
                    border: '1px solid var(--accent-border)',
                    color: 'var(--accent-primary)',
                    display: 'inline-flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                    marginBottom: 14,
                  }}
                  aria-hidden="true"
                >
                  <Icon size={20} />
                </div>
                <h3 style={{ fontSize: '1.02rem', fontWeight: 700, margin: '0 0 6px' }}>{title}</h3>
                <p style={{ margin: 0, fontSize: '0.89rem', color: 'var(--text-secondary)', lineHeight: 1.58 }}>
                  {desc}
                </p>
              </article>
            ))}
          </div>
        </div>
      </section>

      {/* 4. SUPPORTED PLANT DISEASES */}
      <section className="landing-section landing-section-alt">
        <div className="container">
          <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'flex-end', gap: 16, marginBottom: 28 }}>
            <div className="section-header" style={{ marginBottom: 0 }}>
              <div className="section-kicker">Taxonomy Coverage</div>
              <h2 className="section-title">
                {diseaseCount} Diseases &amp; {healthyCount} Healthy Classes Across {SUPPORTED_SPECIES.length} Crops
              </h2>
              <p className="section-desc">
                Select any supported crop to explore known symptoms, causes, prevention methods, and management guidance.
              </p>
            </div>
            <Link to="/diseases" className="btn btn-secondary">
              <span>Browse Full Disease Library</span>
              <ArrowRight size={16} aria-hidden="true" />
            </Link>
          </div>

          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 10 }}>
            {SUPPORTED_SPECIES.map((species) => {
              const count = DISEASE_CATALOG.filter((item) => item.plant === species).length;
              return (
                <Link
                  key={species}
                  to={`/diseases?species=${encodeURIComponent(species)}`}
                  className="card card-interactive"
                  style={{
                    padding: '12px 16px',
                    borderRadius: 'var(--radius-md)',
                    display: 'inline-flex',
                    alignItems: 'center',
                    gap: 10,
                  }}
                >
                  <Leaf size={15} style={{ color: 'var(--color-secondary)' }} aria-hidden="true" />
                  <span style={{ fontWeight: 600, fontSize: '0.9rem' }}>{species}</span>
                  <span className="badge badge-neutral tabular">{count}</span>
                </Link>
              );
            })}
          </div>
        </div>
      </section>

      {/* 5. MODEL TRANSPARENCY SUMMARY */}
      <section className="landing-section">
        <div className="container">
          <div className="card" style={{ padding: '28px 30px' }}>
            <div className="two-col-grid" style={{ marginBottom: 0, alignItems: 'center' }}>
              <div>
                <div className="section-kicker">Scientific Transparency</div>
                <h2 className="section-title">Verified Model Performance &amp; Real-World Limits</h2>
                <p style={{ fontSize: '0.94rem', color: 'var(--text-secondary)', lineHeight: 1.65, margin: '0 0 14px' }}>
                  FloraGuard AI runs <strong>{MODEL_TRANSPARENCY_SPECS.architecture}</strong> (Track B field-adapted) trained on{' '}
                  {MODEL_TRANSPARENCY_SPECS.datasets.plantVillage.trainCount} PlantVillage lab images plus{' '}
                  1,970 PlantDoc field images. On strictly held-out test sets, in-domain PlantVillage accuracy is{' '}
                  <strong>{MODEL_TRANSPARENCY_SPECS.metrics.inDomainTest.accuracy}</strong> while unseen PlantDoc
                  field accuracy is <strong>{MODEL_TRANSPARENCY_SPECS.metrics.externalFieldPlantDoc.rawTestAccuracy}</strong> Top-1
                  (<strong>{MODEL_TRANSPARENCY_SPECS.metrics.externalFieldPlantDoc.rawTestTop3Accuracy}</strong> Top-3).
                  Controlled lab accuracy does not guarantee equivalent real-world field performance.
                </p>
                <Link to="/transparency" className="btn btn-secondary">
                  <ShieldCheck size={16} aria-hidden="true" />
                  <span>Read Full Model Transparency Report</span>
                </Link>
              </div>

              <div className="equal-two-col" style={{ marginBottom: 0, gap: 12 }}>
                <div style={{ background: 'var(--bg-primary)', border: '1px solid var(--border-subtle)', borderRadius: 'var(--radius-md)', padding: 16 }}>
                  <div style={{ fontSize: '0.78rem', color: 'var(--text-muted)', fontWeight: 600 }}>PlantVillage Test</div>
                  <div className="tabular" style={{ fontSize: '1.6rem', fontWeight: 800, color: 'var(--status-healthy)', marginTop: 4 }}>
                    {MODEL_TRANSPARENCY_SPECS.metrics.inDomainTest.accuracy}
                  </div>
                  <div style={{ fontSize: '0.78rem', color: 'var(--text-secondary)', marginTop: 4 }}>
                    8,123 controlled lab images
                  </div>
                </div>
                <div style={{ background: 'var(--bg-primary)', border: '1px solid var(--border-subtle)', borderRadius: 'var(--radius-md)', padding: 16 }}>
                  <div style={{ fontSize: '0.78rem', color: 'var(--text-muted)', fontWeight: 600 }}>PlantDoc Unseen Test</div>
                  <div className="tabular" style={{ fontSize: '1.6rem', fontWeight: 800, color: 'var(--status-warning)', marginTop: 4 }}>
                    {MODEL_TRANSPARENCY_SPECS.metrics.externalFieldPlantDoc.rawTestAccuracy}
                  </div>
                  <div style={{ fontSize: '0.78rem', color: 'var(--text-secondary)', marginTop: 4 }}>
                    {MODEL_TRANSPARENCY_SPECS.metrics.externalFieldPlantDoc.rawTestTop3Accuracy} Top-3 · 236 field photos
                  </div>
                </div>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* 6. FAQ */}
      <section className="landing-section landing-section-alt">
        <div className="container">
          <div className="section-header">
            <div className="section-kicker">FAQ</div>
            <h2 className="section-title">Common Questions</h2>
          </div>

          <div className="faq-list">
            {FAQ_ITEMS.map(({ q, a }) => (
              <details key={q} className="faq-item">
                <summary className="faq-question">{q}</summary>
                <p className="faq-answer">{a}</p>
              </details>
            ))}
          </div>
        </div>
      </section>
    </main>
  );
}

export default Home;
