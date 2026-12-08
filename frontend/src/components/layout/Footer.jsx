import { Link } from 'react-router-dom';
import { Leaf } from 'lucide-react';

export function Footer() {
  return (
    <footer className="site-footer no-print">
      <div className="container">
        <div className="footer-grid">
          <div>
            <Link to="/" className="brand-logo" style={{ marginBottom: 12 }}>
              <span className="brand-icon" aria-hidden="true">
                <Leaf size={18} />
              </span>
              <span>FloraGuard AI</span>
            </Link>
            <p style={{ margin: 0, fontSize: '0.88rem', color: 'var(--text-secondary)', lineHeight: 1.6, maxWidth: '38ch' }}>
              AI-assisted plant leaf screening powered by AgriVision-CNN across 38 verified crop
              health classes, paired with uncertainty rejection and Grad-CAM attention maps.
            </p>
          </div>

          <div>
            <div className="footer-heading">Platform</div>
            <ul className="footer-links">
              <li><Link to="/">Home</Link></li>
              <li><Link to="/detection">Detect Disease</Link></li>
              <li><Link to="/diseases">Disease Library</Link></li>
              <li><Link to="/how-it-works">How It Works</Link></li>
            </ul>
          </div>

          <div>
            <div className="footer-heading">Trust &amp; Records</div>
            <ul className="footer-links">
              <li><Link to="/transparency">Model Transparency</Link></li>
              <li><Link to="/history">Scan History</Link></li>
              <li><Link to="/settings">System Settings</Link></li>
            </ul>
          </div>

          <div>
            <div className="footer-heading">Scientific Notice</div>
            <p style={{ margin: 0, fontSize: '0.82rem', color: 'var(--text-secondary)', lineHeight: 1.55 }}>
              Outputs are decision-support estimates trained on controlled PlantVillage leaf imagery.
              They do not replace laboratory pathology or certified agricultural extension diagnosis.
            </p>
          </div>
        </div>

        <div className="footer-bottom">
          <span>FloraGuard AI · AgriVision-CNN (38 Classes · 14 Plant Species)</span>
          <span>Educational &amp; Agronomic Decision Support</span>
        </div>
      </div>
    </footer>
  );
}

export default Footer;
