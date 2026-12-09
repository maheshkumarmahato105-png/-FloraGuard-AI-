import { useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import {
  AlertTriangle,
  ArrowRight,
  BookOpen,
  CheckCircle2,
  ChevronDown,
  Eye,
  FileSearch,
  Leaf,
  ScanSearch,
  ShieldAlert,
  ShieldCheck,
  UploadCloud,
} from 'lucide-react';
import { DISEASE_CATALOG, MODEL_TRANSPARENCY_SPECS, SUPPORTED_SPECIES } from '../data/diseases';
import { Reveal } from '../utils/useScrollReveal';

const HERO_SAMPLES = [
  {
    id: 'healthy',
    src: '/assets/images/healthy_leaf.png',
    webpSrc: '/assets/images/healthy_leaf.webp',
    title: 'Healthy Foliage',
    shortLabel: 'Healthy',
    species: 'Tomato Reference',
    badge: 'Healthy',
    note: 'Uniform green blade without necrotic lesions',
  },
  {
    id: 'early-blight',
    src: '/assets/images/tomato_early_blight.png',
    webpSrc: '/assets/images/tomato_early_blight.webp',
    title: 'Early Blight',
    shortLabel: 'Early Blight',
    species: 'Tomato (Alternaria solani)',
    badge: 'Fungal',
    note: 'Concentric target-ring lesions with chlorotic halo',
  },
  {
    id: 'common-rust',
    src: '/assets/images/corn_rust.png',
    webpSrc: '/assets/images/corn_rust.webp',
    title: 'Common Rust',
    shortLabel: 'Common Rust',
    species: 'Corn (Puccinia sorghi)',
    badge: 'Fungal',
    note: 'Elongated cinnamon-brown pustules across foliage',
  },
  {
    id: 'late-blight',
    src: '/assets/images/potato_late_blight.png',
    webpSrc: '/assets/images/potato_late_blight.webp',
    title: 'Late Blight',
    shortLabel: 'Late Blight',
    species: 'Potato (P. infestans)',
    badge: 'Oomycete',
    note: 'Water-soaked dark margins during humid conditions',
  },
];

const WORKFLOW_STEPS = [
  {
    step: '01',
    title: 'Upload or Capture',
    desc: 'Select a clear, evenly lit photograph of a single plant leaf (JPG, PNG, or WEBP up to 10 MB; auto-resized to ≤ 512 px before upload).',
    icon: UploadCloud,
  },
  {
    step: '02',
    title: 'Quality & Leaf Screening',
    desc: 'Sharpness, exposure, contrast, and botanical foliage checks reject blurry shots, dark photos, and non-plant scenes early.',
    icon: FileSearch,
  },
  {
    step: '03',
    title: 'Calibrated Classification',
    desc: 'AgriVision-CNN computes top-3 probabilities alongside Shannon entropy, top-2 margin, and shift-invariant OOD gating.',
    icon: ShieldCheck,
  },
  {
    step: '04',
    title: 'Visual Attention & Care',
    desc: 'Inspect optional Grad-CAM focus overlays, top-3 differential candidates, symptoms, and practical prevention guidance.',
    icon: BookOpen,
  },
];

const PLATFORM_FEATURES = [
  {
    title: '38-Class Leaf Taxonomy',
    desc: 'Covers 14 fruit, vegetable, and field crops — identifying both major plant pathogens and healthy leaf references without guessing beyond verified labels.',
    icon: Leaf,
    featured: true,
  },
  {
    title: 'Honest Uncertainty Rejection',
    desc: 'Uses calibrated confidence tiers, entropy, top-2 margin, and shift-invariant logit-gap checks to flag ambiguous or out-of-domain leaves instead of overpromising.',
    icon: AlertTriangle,
    featured: true,
  },
  {
    title: 'Pre-Inference Quality Gate',
    desc: 'Screens sharpness, brightness, contrast, and foliar texture before inference so screenshots and non-leaf photos are filtered cleanly.',
    icon: ShieldAlert,
  },
  {
    title: 'Grad-CAM Visual Attention',
    desc: 'Inspect approximate focus regions rendered directly over the preprocessed leaf alongside clear scientific caveats.',
    icon: Eye,
  },
  {
    title: 'Actionable Crop Care Guidance',
    desc: 'Structured symptom checklists, cultural prevention practices, and safe extension-aligned management steps tailored per class.',
    icon: CheckCircle2,
  },
  {
    title: 'Persistent Scan History',
    desc: 'Revisit prior scans from the persistent backend database, filter past records, and print clean A4 diagnostic summaries.',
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
  const [activeSampleIdx, setActiveSampleIdx] = useState(0);
  const touchStartX = useRef(null);

  const activeSample = HERO_SAMPLES[activeSampleIdx] || HERO_SAMPLES[0];
  const diseaseCount = DISEASE_CATALOG.filter((d) => !d.isHealthy).length;
  const healthyCount = DISEASE_CATALOG.filter((d) => d.isHealthy).length;

  const handleStageTouchStart = (e) => {
    touchStartX.current = e.touches?.[0]?.clientX ?? null;
  };

  const handleStageTouchEnd = (e) => {
    if (touchStartX.current === null) return;
    const endX = e.changedTouches?.[0]?.clientX;
    if (typeof endX !== 'number') {
      touchStartX.current = null;
      return;
    }
    const deltaX = endX - touchStartX.current;
    touchStartX.current = null;
    if (Math.abs(deltaX) < 36) return;
    setActiveSampleIdx((prev) =>
      deltaX < 0
        ? (prev + 1) % HERO_SAMPLES.length
        : (prev - 1 + HERO_SAMPLES.length) % HERO_SAMPLES.length
    );
  };

  const handleStageKeyDown = (e) => {
    if (e.key === 'ArrowRight') {
      e.preventDefault();
      setActiveSampleIdx((prev) => (prev + 1) % HERO_SAMPLES.length);
    } else if (e.key === 'ArrowLeft') {
      e.preventDefault();
      setActiveSampleIdx((prev) => (prev - 1 + HERO_SAMPLES.length) % HERO_SAMPLES.length);
    }
  };

  return (
    <main id="main-content" className="page-enter">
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

      {/* 1. APPLE-INSPIRED HERO SECTION */}
      <section className="hero-shell">
        <div className="container">
          <div className="hero-grid">
            <div>
              <div className="eyebrow-pill hero-stagger" style={{ '--stagger-delay': '40ms' }}>
                <Leaf size={14} aria-hidden="true" />
                <span>AgriVision-CNN · {DISEASE_CATALOG.length} Supported Leaf Classes</span>
              </div>

              <h1 className="landing-hero-title hero-stagger" style={{ '--stagger-delay': '110ms' }}>
                Healthy Plants Start With{' '}
                <span className="hero-title-emphasis">Early Detection.</span>
              </h1>

              <p className="landing-hero-subtitle hero-stagger" style={{ '--stagger-delay': '180ms' }}>
                Analyze plant leaf images with AI to identify potential diseases, understand
                symptoms, and explore practical treatment guidance.
              </p>

              <div className="hero-cta-row hero-stagger" style={{ '--stagger-delay': '250ms' }}>
                <Link to="/detection" className="btn btn-primary btn-lg hero-cta-pill">
                  <ScanSearch size={18} aria-hidden="true" />
                  <span>Detect Plant Disease</span>
                </Link>
                <Link to="/diseases" className="btn btn-secondary btn-lg hero-cta-pill">
                  <BookOpen size={18} aria-hidden="true" />
                  <span>Explore Diseases</span>
                </Link>
              </div>

              <div className="hero-trust-row hero-stagger" style={{ '--stagger-delay': '320ms' }}>
                <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                  <CheckCircle2 size={15} style={{ color: 'var(--status-healthy)' }} aria-hidden="true" />
                  {SUPPORTED_SPECIES.length} Crop Species
                </span>
                <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                  <CheckCircle2 size={15} style={{ color: 'var(--status-healthy)' }} aria-hidden="true" />
                  Calibrated Top-3 &amp; OOD Checks
                </span>
                <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                  <CheckCircle2 size={15} style={{ color: 'var(--status-healthy)' }} aria-hidden="true" />
                  Grad-CAM Attention Maps
                </span>
              </div>
            </div>

            {/* Interactive Reference Specimen Stage */}
            <div
              className="apple-specimen-stage hero-stagger"
              style={{ '--stagger-delay': '190ms' }}
              aria-label="Representative crop leaf reference photographs"
            >
              <div
                className="apple-specimen-viewport"
                onTouchStart={handleStageTouchStart}
                onTouchEnd={handleStageTouchEnd}
                onKeyDown={handleStageKeyDown}
              >
                {HERO_SAMPLES.map((sample, idx) => (
                  <div
                    key={sample.id}
                    className={`apple-specimen-slide${idx === activeSampleIdx ? ' active' : ''}`}
                    aria-hidden={idx !== activeSampleIdx}
                  >
                    <picture>
                      <source srcSet={sample.webpSrc} type="image/webp" />
                      <img
                        src={sample.src}
                        alt={`${sample.species} — ${sample.title}`}
                        width="768"
                        height="576"
                        loading={idx === 0 ? 'eager' : 'lazy'}
                        decoding="async"
                        fetchPriority={idx === 0 ? 'high' : 'low'}
                      />
                    </picture>
                  </div>
                ))}

                <div className="apple-specimen-hud">
                  <div style={{ minWidth: 0 }}>
                    <div className="apple-specimen-hud-title">
                      {activeSample.title} · {activeSample.species}
                    </div>
                    <div className="apple-specimen-hud-sub">{activeSample.note}</div>
                  </div>
                  <span className="apple-specimen-hud-pill">{activeSample.badge}</span>
                </div>
              </div>

              <div className="apple-specimen-switcher" role="tablist" aria-label="Select reference leaf specimen">
                {HERO_SAMPLES.map((sample, idx) => (
                  <button
                    key={sample.id}
                    type="button"
                    role="tab"
                    aria-selected={idx === activeSampleIdx}
                    className={`apple-specimen-tab${idx === activeSampleIdx ? ' active' : ''}`}
                    onClick={() => setActiveSampleIdx(idx)}
                  >
                    <picture>
                      <source srcSet={sample.webpSrc} type="image/webp" />
                      <img
                        src={sample.src}
                        alt=""
                        width="68"
                        height="48"
                        loading="lazy"
                        decoding="async"
                        className="apple-specimen-thumb"
                        aria-hidden="true"
                      />
                    </picture>
                    <span>{sample.shortLabel}</span>
                  </button>
                ))}
              </div>

              <p
                style={{
                  margin: '10px 6px 2px',
                  fontSize: '0.75rem',
                  color: 'var(--text-muted)',
                  textAlign: 'center',
                }}
              >
                Reference leaf specimens. Screening results are decision-support estimates, not a guaranteed clinical diagnosis.
              </p>
            </div>
          </div>
        </div>
      </section>

      {/* 2. HOW IT WORKS */}
      <section id="how-it-works" className="landing-section landing-section-alt">
        <div className="container">
          <Reveal className="section-header-centered">
            <div className="section-kicker">Workflow</div>
            <h2 className="section-title">Designed for Careful Leaf Screening.</h2>
            <p className="section-desc">
              Every uploaded photograph flows through multi-stage quality validation, botanical
              screening, calibrated classification, and uncertainty checks before a result appears.
            </p>
          </Reveal>

          <div className="apple-pipeline-grid">
            {WORKFLOW_STEPS.map(({ step, title, desc, icon: Icon }, idx) => (
              <Reveal key={step} as="article" delay={idx * 70} className="card card-interactive step-card">
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                  <span className="step-number">{step}</span>
                  <Icon size={20} style={{ color: 'var(--color-secondary)' }} aria-hidden="true" />
                </div>
                <h3 style={{ fontSize: '1.05rem', fontWeight: 700, margin: '4px 0 0', letterSpacing: '-0.015em' }}>
                  {title}
                </h3>
                <p style={{ margin: 0, fontSize: '0.89rem', color: 'var(--text-secondary)', lineHeight: 1.58 }}>
                  {desc}
                </p>
              </Reveal>
            ))}
          </div>
        </div>
      </section>

      {/* 3. BENTO CAPABILITIES */}
      <section className="landing-section">
        <div className="container">
          <Reveal className="section-header">
            <div className="section-kicker">Capabilities</div>
            <h2 className="section-title">Precision Tools Built on Honest AI.</h2>
            <p className="section-desc">
              Built to help growers, students, and extension teams inspect foliar symptoms early
              while clearly communicating confidence and model boundaries.
            </p>
          </Reveal>

          <div className="apple-bento-grid">
            {PLATFORM_FEATURES.map(({ title, desc, icon: Icon, featured }, idx) => (
              <Reveal
                key={title}
                as="article"
                delay={idx * 55}
                className={`apple-bento-card${featured ? ' featured' : ''}`}
              >
                <div className="apple-bento-icon" aria-hidden="true">
                  <Icon size={21} />
                </div>
                <h3 style={{ fontSize: '1.06rem', fontWeight: 700, margin: '0 0 8px', letterSpacing: '-0.015em' }}>
                  {title}
                </h3>
                <p style={{ margin: 0, fontSize: '0.9rem', color: 'var(--text-secondary)', lineHeight: 1.62 }}>
                  {desc}
                </p>
              </Reveal>
            ))}
          </div>
        </div>
      </section>

      {/* 4. SUPPORTED CROPS & DISEASE COVERAGE */}
      <section className="landing-section landing-section-alt">
        <div className="container">
          <Reveal
            style={{
              display: 'flex',
              flexWrap: 'wrap',
              justifyContent: 'space-between',
              alignItems: 'flex-end',
              gap: 16,
              marginBottom: 28,
            }}
          >
            <div className="section-header" style={{ marginBottom: 0 }}>
              <div className="section-kicker">Taxonomy Coverage</div>
              <h2 className="section-title">
                {diseaseCount} Diseases &amp; {healthyCount} Healthy Classes Across {SUPPORTED_SPECIES.length} Crops
              </h2>
              <p className="section-desc">
                Select any supported crop to explore documented symptoms, causes, prevention methods, and management guidance.
              </p>
            </div>
            <Link to="/diseases" className="btn btn-secondary hero-cta-pill">
              <span>Browse Full Disease Library</span>
              <ArrowRight size={16} aria-hidden="true" />
            </Link>
          </Reveal>

          <Reveal delay={90} className="apple-species-grid">
            {SUPPORTED_SPECIES.map((species) => {
              const count = DISEASE_CATALOG.filter((item) => item.plant === species).length;
              return (
                <Link
                  key={species}
                  to={`/diseases?species=${encodeURIComponent(species)}`}
                  className="apple-species-pill"
                >
                  <Leaf size={15} style={{ color: 'var(--color-secondary)' }} aria-hidden="true" />
                  <span>{species}</span>
                  <span className="badge badge-neutral tabular">{count}</span>
                </Link>
              );
            })}
          </Reveal>
        </div>
      </section>

      {/* 5. SCIENTIFIC TRANSPARENCY & BENCHMARKS */}
      <section className="landing-section">
        <div className="container">
          <Reveal className="card apple-transparency-card">
            <div className="two-col-grid" style={{ marginBottom: 0, alignItems: 'center' }}>
              <div>
                <div className="section-kicker">Scientific Transparency</div>
                <h2 className="section-title">Measured in the Lab. Tested in the Field.</h2>
                <p style={{ fontSize: '0.95rem', color: 'var(--text-secondary)', lineHeight: 1.66, margin: '0 0 18px' }}>
                  FloraGuard AI runs <strong>{MODEL_TRANSPARENCY_SPECS.architecture}</strong> (Track B field-adapted) trained on{' '}
                  {MODEL_TRANSPARENCY_SPECS.datasets.plantVillage.trainCount} PlantVillage lab images plus{' '}
                  1,970 PlantDoc field images. On strictly held-out test sets, in-domain PlantVillage accuracy is{' '}
                  <strong>{MODEL_TRANSPARENCY_SPECS.metrics.inDomainTest.accuracy}</strong> while unseen PlantDoc
                  field accuracy is <strong>{MODEL_TRANSPARENCY_SPECS.metrics.externalFieldPlantDoc.rawTestAccuracy}</strong> Top-1
                  (<strong>{MODEL_TRANSPARENCY_SPECS.metrics.externalFieldPlantDoc.rawTestTop3Accuracy}</strong> Top-3).
                  Controlled lab accuracy does not guarantee equivalent real-world field performance.
                </p>
                <Link to="/transparency" className="btn btn-secondary hero-cta-pill">
                  <ShieldCheck size={16} aria-hidden="true" />
                  <span>Read Full Model Transparency Report</span>
                </Link>
              </div>

              <div className="equal-two-col" style={{ marginBottom: 0, gap: 14 }}>
                <div className="apple-metric-tile">
                  <div style={{ fontSize: '0.78rem', color: 'var(--text-muted)', fontWeight: 600 }}>
                    PlantVillage Held-Out Test
                  </div>
                  <div className="apple-metric-value tabular" style={{ color: 'var(--status-healthy)' }}>
                    {MODEL_TRANSPARENCY_SPECS.metrics.inDomainTest.accuracy}
                  </div>
                  <div style={{ fontSize: '0.79rem', color: 'var(--text-secondary)', marginTop: 6 }}>
                    8,123 controlled lab images
                  </div>
                  <div className="apple-metric-track" aria-hidden="true">
                    <div
                      className="apple-metric-fill"
                      style={{ width: '97.14%', background: 'var(--status-healthy)' }}
                    />
                  </div>
                </div>

                <div className="apple-metric-tile">
                  <div style={{ fontSize: '0.78rem', color: 'var(--text-muted)', fontWeight: 600 }}>
                    PlantDoc Unseen Field Test
                  </div>
                  <div className="apple-metric-value tabular" style={{ color: 'var(--status-warning)' }}>
                    {MODEL_TRANSPARENCY_SPECS.metrics.externalFieldPlantDoc.rawTestAccuracy}
                  </div>
                  <div style={{ fontSize: '0.79rem', color: 'var(--text-secondary)', marginTop: 6 }}>
                    {MODEL_TRANSPARENCY_SPECS.metrics.externalFieldPlantDoc.rawTestTop3Accuracy} Top-3 · 236 field photos
                  </div>
                  <div className="apple-metric-track" aria-hidden="true">
                    <div
                      className="apple-metric-fill"
                      style={{ width: '29.66%', background: 'var(--status-warning)' }}
                    />
                  </div>
                </div>
              </div>
            </div>
          </Reveal>
        </div>
      </section>

      {/* 6. FAQ ACCORDION */}
      <section className="landing-section landing-section-alt">
        <div className="container">
          <Reveal className="section-header-centered">
            <div className="section-kicker">FAQ</div>
            <h2 className="section-title">Common Questions</h2>
          </Reveal>

          <Reveal delay={70} className="faq-list">
            {FAQ_ITEMS.map(({ q, a }) => (
              <details key={q} className="faq-item">
                <summary className="faq-question">
                  <span>{q}</span>
                  <ChevronDown size={18} className="faq-chevron" aria-hidden="true" />
                </summary>
                <p className="faq-answer">{a}</p>
              </details>
            ))}
          </Reveal>
        </div>
      </section>

      {/* 7. CLOSING INVITATION */}
      <section className="landing-section">
        <div className="container">
          <Reveal className="apple-cta-band">
            <h2>Ready to Screen Your Plant Leaf?</h2>
            <p>
              Upload a photograph to inspect calibrated top-3 disease possibilities, uncertainty
              signals, Grad-CAM visual attention, and preventive crop care guidance.
            </p>
            <div style={{ display: 'flex', justifyContent: 'center', flexWrap: 'wrap', gap: 12 }}>
              <Link
                to="/detection"
                className="btn btn-lg hero-cta-pill"
                style={{ background: '#ffffff', color: '#143326', border: '1px solid #ffffff' }}
              >
                <ScanSearch size={18} aria-hidden="true" />
                <span>Start Leaf Detection</span>
              </Link>
              <Link
                to="/how-it-works"
                className="btn btn-lg hero-cta-pill"
                style={{
                  background: 'rgba(255, 255, 255, 0.12)',
                  color: '#ffffff',
                  border: '1px solid rgba(255, 255, 255, 0.28)',
                }}
              >
                <span>See Full Pipeline</span>
                <ArrowRight size={17} aria-hidden="true" />
              </Link>
            </div>
          </Reveal>
        </div>
      </section>
    </main>
  );
}

export default Home;
