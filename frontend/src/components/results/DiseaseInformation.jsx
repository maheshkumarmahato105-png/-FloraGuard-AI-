import { AlertTriangle, BookOpen, Info, ShieldCheck, Stethoscope, Wrench } from 'lucide-react';

export function DiseaseInformation({ diseaseInfo, isUncertain = false }) {
  // Never display fabricated guidance when no candidate info was returned on a rejected scan
  if (!diseaseInfo) {
    if (isUncertain) {
      return null;
    }
    return (
      <section className="card" aria-label="Disease information">
        <div className="card-header">
          <h3 className="card-title">
            <BookOpen size={17} aria-hidden="true" />
            Disease &amp; Agronomic Guidance
          </h3>
        </div>
        <div className="alert alert-info">
          <Info size={18} className="alert-icon" aria-hidden="true" />
          <div className="alert-body">
            <p className="alert-title">Detailed guidance unavailable for this record</p>
            <p className="alert-text">
              Run a new scan or inspect the Disease Library to view symptoms, prevention practices,
              and recommended next steps for this crop class.
            </p>
          </div>
        </div>
      </section>
    );
  }

  const isHealthy = Boolean(diseaseInfo.is_healthy);
  const advisoryOnly = Boolean(isUncertain || diseaseInfo.advisory_only);
  const sections = [
    {
      key: 'symptoms',
      title: isHealthy ? 'Healthy Visual Indicators' : 'Observed Symptoms',
      icon: Stethoscope,
      items: diseaseInfo.symptoms || [],
    },
    {
      key: 'prevention',
      title: 'Prevention Practices',
      icon: ShieldCheck,
      items: diseaseInfo.prevention || [],
    },
    {
      key: 'treatment',
      title: isHealthy
        ? 'Recommended Next Steps'
        : advisoryOnly
          ? 'Treatment Advisory (Verify Symptoms First)'
          : 'Treatment Guidance',
      icon: Wrench,
      items: diseaseInfo.treatment || [],
    },
  ];

  return (
    <section className="card" aria-label="Disease information and treatment guidance">
      {advisoryOnly ? (
        <div className="alert alert-warning" role="note" style={{ marginBottom: 16 }}>
          <AlertTriangle size={18} className="alert-icon" aria-hidden="true" />
          <div className="alert-body">
            <p className="alert-title">Advisory Reference Only — Unconfirmed Candidate</p>
            <p className="alert-text">
              Model confidence is uncertain for this photograph. Use the symptoms below to inspect
              the physical leaf carefully, and do not apply treatments without confirming with a
              certified agronomist or extension office.
            </p>
          </div>
        </div>
      ) : null}

      <div className="card-header">
        <div>
          <h2 className="card-title">
            <BookOpen size={17} aria-hidden="true" />
            {diseaseInfo.disease_name || 'Agronomic Reference'}
            {advisoryOnly ? ' (Leading Candidate Advisory)' : ''}
          </h2>
          {diseaseInfo.affected_plant ? (
            <p className="card-subtitle">Host crop: {diseaseInfo.affected_plant}</p>
          ) : null}
        </div>
      </div>

      {diseaseInfo.summary ? (
        <p style={{ margin: '0 0 18px', color: 'var(--text-main)', fontSize: '0.94rem', lineHeight: 1.6 }}>
          {diseaseInfo.summary}
        </p>
      ) : null}

      <div
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))',
          gap: 16,
        }}
      >
        {sections.map(({ key, title, icon: Icon, items }) => (
          <div
            key={key}
            style={{
              background: 'var(--bg-primary)',
              border: '1px solid var(--border-subtle)',
              borderRadius: 'var(--radius-md)',
              padding: 16,
            }}
          >
            <h3
              style={{
                margin: 0,
                fontSize: '0.92rem',
                fontWeight: 700,
                display: 'flex',
                alignItems: 'center',
                gap: 7,
              }}
            >
              <Icon size={15} style={{ color: 'var(--accent-primary)' }} aria-hidden="true" />
              {title}
            </h3>
            {items.length > 0 ? (
              <ul className="guidance-list">
                {items.map((item, idx) => (
                  <li key={idx}>{item}</li>
                ))}
              </ul>
            ) : (
              <p style={{ margin: '8px 0 0', fontSize: '0.84rem', color: 'var(--text-muted)' }}>
                No specific guidance entries returned.
              </p>
            )}
          </div>
        ))}
      </div>

      {diseaseInfo.disclaimer ? (
        <div className="xai-caption" style={{ marginTop: 16 }}>
          <strong>Disclaimer:</strong> {diseaseInfo.disclaimer}
        </div>
      ) : null}
    </section>
  );
}

export default DiseaseInformation;
