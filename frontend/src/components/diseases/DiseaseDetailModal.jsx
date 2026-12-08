import { useEffect } from 'react';
import { Link } from 'react-router-dom';
import { ScanSearch, ShieldCheck, Stethoscope, Wrench, X } from 'lucide-react';
import StatusIndicator from '../common/StatusIndicator';
import { EDUCATIONAL_DISCLAIMER } from '../../data/diseases';

export function DiseaseDetailModal({ item, onClose }) {
  useEffect(() => {
    if (!item) return undefined;
    const onKeyDown = (e) => {
      if (e.key === 'Escape') onClose?.();
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [item, onClose]);

  if (!item) return null;

  return (
    <div
      className="modal-backdrop"
      role="dialog"
      aria-modal="true"
      aria-labelledby="disease-modal-title"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose?.();
      }}
    >
      <div className="modal-panel modal-lg">
        <div className="modal-header">
          <div>
            <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap', marginBottom: 6 }}>
              <span className="badge badge-sage">{item.plant}</span>
              <StatusIndicator
                label={item.isHealthy ? 'Healthy Reference' : 'Pathology Profile'}
                tone={item.isHealthy ? 'healthy' : 'danger'}
              />
              <span className="mono" style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>
                {item.canonicalClass}
              </span>
            </div>
            <h2 id="disease-modal-title" className="modal-title" style={{ fontSize: '1.35rem' }}>
              {item.plant} — {item.disease}
            </h2>
            <div style={{ fontSize: '0.84rem', color: 'var(--text-secondary)', marginTop: 2 }}>
              Category: {item.category}
            </div>
          </div>

          <button
            type="button"
            className="btn btn-ghost btn-icon"
            onClick={onClose}
            aria-label="Close disease details"
          >
            <X size={18} />
          </button>
        </div>

        {item.image ? (
          <div
            style={{
              maxHeight: 220,
              borderRadius: 'var(--radius-md)',
              overflow: 'hidden',
              marginBottom: 16,
              border: '1px solid var(--border-subtle)',
              background: 'var(--bg-secondary)',
            }}
          >
            <img
              src={item.image}
              alt={`${item.plant} — ${item.disease} example`}
              style={{ width: '100%', maxHeight: 220, objectFit: 'contain' }}
            />
          </div>
        ) : null}

        <p style={{ margin: '0 0 18px', fontSize: '0.94rem', color: 'var(--text-main)', lineHeight: 1.6 }}>
          {item.summary}
        </p>

        <div
          style={{
            display: 'grid',
            gridTemplateColumns: 'repeat(auto-fit, minmax(210px, 1fr))',
            gap: 14,
          }}
        >
          <div style={{ background: 'var(--bg-primary)', border: '1px solid var(--border-subtle)', borderRadius: 'var(--radius-md)', padding: 14 }}>
            <h3 style={{ fontSize: '0.9rem', fontWeight: 700, margin: '0 0 8px', display: 'flex', alignItems: 'center', gap: 7 }}>
              <Stethoscope size={15} style={{ color: 'var(--accent-primary)' }} aria-hidden="true" />
              Visual Signs &amp; Symptoms
            </h3>
            <ul className="guidance-list" style={{ marginTop: 0 }}>
              {item.symptoms.map((s, i) => (
                <li key={i}>{s}</li>
              ))}
            </ul>
          </div>

          <div style={{ background: 'var(--bg-primary)', border: '1px solid var(--border-subtle)', borderRadius: 'var(--radius-md)', padding: 14 }}>
            <h3 style={{ fontSize: '0.9rem', fontWeight: 700, margin: '0 0 8px', display: 'flex', alignItems: 'center', gap: 7 }}>
              <ShieldCheck size={15} style={{ color: 'var(--accent-primary)' }} aria-hidden="true" />
              Prevention Practices
            </h3>
            <ul className="guidance-list" style={{ marginTop: 0 }}>
              {item.prevention.map((p, i) => (
                <li key={i}>{p}</li>
              ))}
            </ul>
          </div>

          <div style={{ background: 'var(--bg-primary)', border: '1px solid var(--border-subtle)', borderRadius: 'var(--radius-md)', padding: 14 }}>
            <h3 style={{ fontSize: '0.9rem', fontWeight: 700, margin: '0 0 8px', display: 'flex', alignItems: 'center', gap: 7 }}>
              <Wrench size={15} style={{ color: 'var(--accent-primary)' }} aria-hidden="true" />
              Recommended Care
            </h3>
            <ul className="guidance-list" style={{ marginTop: 0 }}>
              {item.treatment.map((t, i) => (
                <li key={i}>{t}</li>
              ))}
            </ul>
          </div>
        </div>

        <div className="xai-caption" style={{ marginTop: 16 }}>
          <strong>Educational Note:</strong> {EDUCATIONAL_DISCLAIMER}
        </div>

        <div className="modal-footer">
          <button type="button" className="btn btn-secondary" onClick={onClose}>
            Close
          </button>
          <Link to="/detection" className="btn btn-primary" onClick={onClose}>
            <ScanSearch size={16} aria-hidden="true" />
            Analyze a Leaf Image
          </Link>
        </div>
      </div>
    </div>
  );
}

export default DiseaseDetailModal;
