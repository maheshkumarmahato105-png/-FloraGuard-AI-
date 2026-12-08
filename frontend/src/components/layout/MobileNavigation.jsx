import { NavLink } from 'react-router-dom';
import { BookOpen, History as HistoryIcon, Home, ScanSearch, ShieldCheck } from 'lucide-react';

const MOBILE_NAV_ITEMS = [
  { to: '/', label: 'Home', icon: Home, end: true },
  { to: '/detection', label: 'Detect', icon: ScanSearch, end: false },
  { to: '/diseases', label: 'Library', icon: BookOpen, end: false },
  { to: '/transparency', label: 'Model', icon: ShieldCheck, end: false },
  { to: '/history', label: 'History', icon: HistoryIcon, end: false },
];

export function MobileNavigation() {
  return (
    <nav className="mobile-nav no-print" aria-label="Mobile bottom navigation">
      <ul className="mobile-nav-list">
        {MOBILE_NAV_ITEMS.map(({ to, label, icon: Icon, end }) => (
          <li key={to} className="mobile-nav-item">
            <NavLink
              to={to}
              end={end}
              className={({ isActive }) => `mobile-nav-link${isActive ? ' active' : ''}`}
            >
              <Icon size={19} aria-hidden="true" />
              <span>{label}</span>
            </NavLink>
          </li>
        ))}
      </ul>
    </nav>
  );
}

export default MobileNavigation;
