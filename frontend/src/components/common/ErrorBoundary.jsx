import React from 'react';

export class ErrorBoundary extends React.Component {
  constructor(props) {
    super(props);
    this.state = { hasError: false, error: null };
  }

  static getDerivedStateFromError(error) {
    return { hasError: true, error };
  }

  componentDidCatch(error, errorInfo) {
    console.error('FloraGuard AI Caught UI Exception:', error, errorInfo);
  }

  handleReset = () => {
    this.setState({ hasError: false, error: null });
    window.location.href = '/';
  };

  render() {
    if (this.state.hasError) {
      return (
        <div
          style={{
            minHeight: '100vh',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            padding: '24px',
            background: 'var(--bg-primary, #f7f6f2)',
            color: 'var(--text-main, #1a2420)',
            fontFamily: 'var(--font-sans, Inter, system-ui, sans-serif)',
          }}
        >
          <div
            className="card"
            style={{
              maxWidth: '520px',
              width: '100%',
              padding: '36px 32px',
              textAlign: 'center',
            }}
          >
            <div
              style={{
                width: '56px',
                height: '56px',
                borderRadius: '50%',
                background: 'var(--status-danger-bg, #fef2f2)',
                color: 'var(--status-danger, #b91c1c)',
                border: '1px solid var(--status-danger-border, #f3b8b8)',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                margin: '0 auto 20px',
                fontSize: '24px',
              }}
              aria-hidden="true"
            >
              !
            </div>
            <h2 style={{ fontSize: '1.35rem', fontWeight: 700, marginBottom: '10px' }}>
              FloraGuard Resilience Safeguard
            </h2>
            <p style={{ fontSize: '0.92rem', color: 'var(--text-secondary)', lineHeight: 1.6, marginBottom: '24px' }}>
              An unexpected interface error was caught. Your saved scan history and backend model remain unaffected.
            </p>
            <div style={{ display: 'flex', gap: '12px', justifyContent: 'center', flexWrap: 'wrap' }}>
              <button
                type="button"
                className="btn btn-secondary"
                onClick={() => window.location.reload()}
              >
                Reload View
              </button>
              <button
                type="button"
                className="btn btn-primary"
                onClick={this.handleReset}
              >
                Return to AI Scanner
              </button>
            </div>
          </div>
        </div>
      );
    }
    return this.props.children;
  }
}

export default ErrorBoundary;
