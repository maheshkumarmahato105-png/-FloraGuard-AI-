import { ArrowUpRight, CheckCircle2, ShieldAlert } from 'lucide-react';
import StatusIndicator from '../common/StatusIndicator';

export function DiseaseCard({ item, onSelect }) {
  return (
    <article
      className="card card-interactive"
      style={{
        display: 'flex',
        flexDirection: 'column',
        justifyContent: 'space-between',
        gap: 14,
        padding: 20,
      }}
    >
      <div>
        {item.image ? (
          <div
            style={{
              height: 136,
              borderRadius: 'var(--radius-md)',
              overflow: 'hidden',
              marginBottom: 14,
              border: '1px solid var(--border-subtle)',
              background: 'var(--bg-secondary)',
            }}
          >
            <img
              src={item.image}
              alt={`${item.plant} — ${item.disease} leaf reference`}
              style={{ width: '100%', height: '100%', objectFit: 'cover' }}
            />
          </div>
        ) : null}

        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', gap: 8, marginBottom: 10 }}>
          <span className="badge badge-sage">{item.plant}</span>
          <StatusIndicator
            label={item.isHealthy ? 'Healthy Reference' : 'Disease'}
            tone={item.isHealthy ? 'healthy' : 'danger'}
          />
        </div>

        <h3 style={{ fontSize: '1.05rem', fontWeight: 700, margin: '0 0 4px', lineHeight: 1.3 }}>
          {item.disease}
        </h3>
        <div style={{ fontSize: '0.79rem', color: 'var(--text-muted)', marginBottom: 10 }}>
          {item.category}
        </div>
        <p style={{ margin: 0, fontSize: '0.88rem', color: 'var(--text-secondary)', lineHeight: 1.55 }}>
          {item.summary}
        </p>

        {item.symptoms?.length ? (
          <div style={{ marginTop: 12, paddingTop: 10, borderTop: '1px solid var(--border-subtle)' }}>
            <div style={{ fontSize: '0.76rem', fontWeight: 700, color: 'var(--text-main)', marginBottom: 4, display: 'flex', alignItems: 'center', gap: 6 }}>
              {item.isHealthy ? (
                <CheckCircle2 size={13} style={{ color: 'var(--status-healthy)' }} aria-hidden="true" />
              ) : (
                <ShieldAlert size={13} style={{ color: 'var(--status-danger)' }} aria-hidden="true" />
              )}
              <span>Key Visual Sign</span>
            </div>
            <p style={{ margin: 0, fontSize: '0.82rem', color: 'var(--text-secondary)', lineHeight: 1.45 }}>
              {item.symptoms[0]}
            </p>
          </div>
        ) : null}
      </div>

      <button
        type="button"
        className="btn btn-secondary btn-sm"
        style={{ width: '100%', justifyContent: 'space-between' }}
        onClick={() => onSelect?.(item)}
      >
        <span>View Symptoms &amp; Care</span>
        <ArrowUpRight size={15} aria-hidden="true" />
      </button>
    </article>
  );
}

export default DiseaseCard;
