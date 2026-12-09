import { useEffect, useState } from 'react';
import { Link, NavLink, useLocation } from 'react-router-dom';
import {
  BookOpen,
  History as HistoryIcon,
  Home,
  Info,
  Leaf,
  Menu,
  Moon,
  RefreshCw,
  ScanSearch,
  Settings as SettingsIcon,
  ShieldCheck,
  Sun,
  X,
} from 'lucide-react';
import { useTheme } from '../../context/ThemeContext';
import StatusIndicator from '../common/StatusIndicator';

export const PRIMARY_NAV_ITEMS = [
  { to: '/', label: 'Home', icon: Home, end: true },
  { to: '/detection', label: 'Detect Disease', icon: ScanSearch, end: false },
  { to: '/diseases', label: 'Disease Library', icon: BookOpen, end: false },
  { to: '/how-it-works', label: 'How It Works', icon: Info, end: false },
  { to: '/transparency', label: 'Model Transparency', icon: ShieldCheck, end: false },
];

export function Navbar({ health, loading, onRefreshHealth }) {
  const { theme, toggleTheme } = useTheme();
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const location = useLocation();

  // Auto-close mobile drawer on route navigation or Escape key
  useEffect(() => {
    setMobileMenuOpen(false);
  }, [location.pathname, location.search]);

  useEffect(() => {
    if (!mobileMenuOpen) return undefined;
    const onKeyDown = (e) => {
      if (e.key === 'Escape') {
        setMobileMenuOpen(false);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [mobileMenuOpen]);

  const statusTone = loading
    ? 'neutral'
    : !health
      ? 'danger'
      : health.status === 'healthy'
        ? 'healthy'
        : health.status === 'degraded'
          ? 'warning'
          : 'danger';

  const statusText = loading
    ? 'Checking…'
    : !health
      ? 'Backend Offline'
      : health.status === 'healthy'
        ? 'Model Ready'
        : health.status === 'degraded'
          ? 'Model Unavailable'
          : 'System Unhealthy';

  return (
    <header className="top-navbar">
      <div className="navbar-inner">
        <Link to="/" className="brand-logo" aria-label="FloraGuard AI Home">
          <span className="brand-icon" aria-hidden="true">
            <Leaf size={19} />
          </span>
          <span>
            <span>FloraGuard AI</span>
            <span className="brand-sub">Plant Pathology</span>
          </span>
        </Link>

        <nav className="nav-menu" aria-label="Primary navigation">
          {PRIMARY_NAV_ITEMS.map(({ to, label, end }) => (
            <NavLink
              key={to}
              to={to}
              end={end}
              className={({ isActive }) => `nav-link-pill${isActive ? ' active' : ''}`}
            >
              <span>{label}</span>
            </NavLink>
          ))}
        </nav>

        <div className="navbar-right">
          <span className="status-label-hide-sm">
            <StatusIndicator
              label={statusText}
              tone={statusTone}
              title={health?.model_status_detail || statusText}
            />
          </span>

          <NavLink
            to="/history"
            className={({ isActive }) =>
              `btn btn-ghost btn-icon navbar-desktop-utility${isActive ? ' active' : ''}`
            }
            aria-label="Scan History"
            title="Scan History"
          >
            <HistoryIcon size={17} aria-hidden="true" />
          </NavLink>

          <NavLink
            to="/settings"
            className={({ isActive }) =>
              `btn btn-ghost btn-icon navbar-desktop-utility${isActive ? ' active' : ''}`
            }
            aria-label="Application Settings"
            title="Application Settings"
          >
            <SettingsIcon size={17} aria-hidden="true" />
          </NavLink>

          {typeof onRefreshHealth === 'function' ? (
            <button
              type="button"
              className="btn btn-secondary btn-icon navbar-desktop-utility"
              onClick={onRefreshHealth}
              aria-label="Refresh backend connection status"
              title="Refresh backend status"
            >
              <RefreshCw size={15} aria-hidden="true" className={loading ? 'spin' : ''} />
            </button>
          ) : null}

          <button
            type="button"
            className="btn btn-secondary btn-icon"
            onClick={toggleTheme}
            aria-label={theme === 'dark' ? 'Switch to light theme' : 'Switch to dark theme'}
            title={theme === 'dark' ? 'Switch to light theme' : 'Switch to dark theme'}
          >
            {theme === 'dark' ? <Sun size={15} aria-hidden="true" /> : <Moon size={15} aria-hidden="true" />}
          </button>

          <button
            type="button"
            className="btn btn-secondary btn-icon mobile-menu-toggle"
            aria-expanded={mobileMenuOpen}
            aria-controls="mobile-nav-drawer"
            aria-label={mobileMenuOpen ? 'Close navigation menu' : 'Open navigation menu'}
            onClick={() => setMobileMenuOpen((prev) => !prev)}
          >
            {mobileMenuOpen ? <X size={17} aria-hidden="true" /> : <Menu size={17} aria-hidden="true" />}
          </button>
        </div>
      </div>

      <nav
        id="mobile-nav-drawer"
        className={`mobile-drawer${mobileMenuOpen ? ' open' : ''}`}
        aria-label="Mobile navigation menu"
        aria-hidden={!mobileMenuOpen}
      >
        <div className="mobile-drawer-inner">
          <div className="mobile-drawer-status-bar">
            <StatusIndicator
              label={statusText}
              tone={statusTone}
              title={health?.model_status_detail || statusText}
            />
            {typeof onRefreshHealth === 'function' ? (
              <button
                type="button"
                tabIndex={mobileMenuOpen ? 0 : -1}
                className="btn btn-secondary btn-sm"
                onClick={onRefreshHealth}
                aria-label="Refresh backend status"
              >
                <RefreshCw size={13} aria-hidden="true" className={loading ? 'spin' : ''} />
                <span>Refresh</span>
              </button>
            ) : null}
          </div>

          {PRIMARY_NAV_ITEMS.map(({ to, label, icon: Icon, end }) => (
            <NavLink
              key={to}
              to={to}
              end={end}
              tabIndex={mobileMenuOpen ? 0 : -1}
              className={({ isActive }) => `nav-link-pill mobile-drawer-link${isActive ? ' active' : ''}`}
              onClick={() => setMobileMenuOpen(false)}
            >
              <Icon size={17} aria-hidden="true" />
              <span>{label}</span>
            </NavLink>
          ))}
          <NavLink
            to="/history"
            tabIndex={mobileMenuOpen ? 0 : -1}
            className={({ isActive }) => `nav-link-pill mobile-drawer-link${isActive ? ' active' : ''}`}
            onClick={() => setMobileMenuOpen(false)}
          >
            <HistoryIcon size={17} aria-hidden="true" />
            <span>Scan History</span>
          </NavLink>
          <NavLink
            to="/settings"
            tabIndex={mobileMenuOpen ? 0 : -1}
            className={({ isActive }) => `nav-link-pill mobile-drawer-link${isActive ? ' active' : ''}`}
            onClick={() => setMobileMenuOpen(false)}
          >
            <SettingsIcon size={17} aria-hidden="true" />
            <span>Settings</span>
          </NavLink>
        </div>
      </nav>
    </header>
  );
}

export default Navbar;
