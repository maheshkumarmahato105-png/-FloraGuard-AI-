import { BrowserRouter, Route, Routes } from 'react-router-dom';
import { ThemeProvider } from './context/ThemeContext';
import { ToastProvider } from './context/ToastContext';
import { useBackendHealth } from './hooks/useBackendHealth';
import ErrorBoundary from './components/common/ErrorBoundary';
import Navbar from './components/layout/Navbar';
import Footer from './components/layout/Footer';
import MobileNavigation from './components/layout/MobileNavigation';
import ToastContainer from './components/common/ToastContainer';
import Home from './pages/Home';
import Detection from './pages/Detection';
import Results from './pages/Results';
import DiseaseLibrary from './pages/DiseaseLibrary';
import HowItWorks from './pages/HowItWorks';
import ModelTransparency from './pages/ModelTransparency';
import History from './pages/History';
import Settings from './pages/Settings';
import NotFound from './pages/NotFound';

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
