import { Suspense, lazy } from 'react';
import { BrowserRouter, Route, Routes } from 'react-router-dom';
import { ThemeProvider } from './context/ThemeContext';
import { ToastProvider } from './context/ToastContext';
import { useBackendHealth } from './hooks/useBackendHealth';
import ErrorBoundary from './components/common/ErrorBoundary';
import LoadingSpinner from './components/common/LoadingSpinner';
import Navbar from './components/layout/Navbar';
import Footer from './components/layout/Footer';
import MobileNavigation from './components/layout/MobileNavigation';
import ToastContainer from './components/common/ToastContainer';
import Home from './pages/Home';

// Route-level code splitting: keeps initial landing bundle lean while splitting heavy screens cleanly
const Detection = lazy(() => import('./pages/Detection'));
const Results = lazy(() => import('./pages/Results'));
const DiseaseLibrary = lazy(() => import('./pages/DiseaseLibrary'));
const HowItWorks = lazy(() => import('./pages/HowItWorks'));
const ModelTransparency = lazy(() => import('./pages/ModelTransparency'));
const History = lazy(() => import('./pages/History'));
const Settings = lazy(() => import('./pages/Settings'));
const NotFound = lazy(() => import('./pages/NotFound'));

function RouteSuspenseFallback() {
  return (
    <main className="page-container" aria-busy="true">
      <div style={{ padding: '48px 0', display: 'flex', justifyContent: 'center' }}>
        <LoadingSpinner label="Loading page…" />
      </div>
    </main>
  );
}

export function AppShell() {
  const healthState = useBackendHealth({ autoFetch: true });

  return (
    <div className="app-shell">
      <a href="#main-content" className="skip-link">
        Skip to main content
      </a>

      <Navbar
        health={healthState.health}
        loading={healthState.loading}
        onRefreshHealth={healthState.refresh}
      />

      <div className="app-main-area">
        <Suspense fallback={<RouteSuspenseFallback />}>
          <Routes>
            <Route path="/" element={<Home healthState={healthState} />} />
            <Route path="/detection" element={<Detection healthState={healthState} />} />
            <Route path="/diseases" element={<DiseaseLibrary />} />
            <Route path="/how-it-works" element={<HowItWorks />} />
            <Route path="/transparency" element={<ModelTransparency healthState={healthState} />} />
            <Route path="/results/:requestId" element={<Results />} />
            <Route path="/history" element={<History />} />
            <Route path="/settings" element={<Settings healthState={healthState} />} />
            <Route path="*" element={<NotFound />} />
          </Routes>
        </Suspense>
        <Footer />
      </div>

      <MobileNavigation />
      <ToastContainer />
    </div>
  );
}

export function App() {
  return (
    <ErrorBoundary>
      <ThemeProvider>
        <ToastProvider>
          <BrowserRouter>
            <AppShell />
          </BrowserRouter>
        </ToastProvider>
      </ThemeProvider>
    </ErrorBoundary>
  );
}

export default App;
