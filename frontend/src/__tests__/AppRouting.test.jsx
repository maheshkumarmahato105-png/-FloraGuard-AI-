import { describe, expect, it, vi, beforeEach } from 'vitest';
import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter } from 'react-router-dom';
import { ThemeProvider } from '../context/ThemeContext';
import { ToastProvider } from '../context/ToastContext';
import { AppShell } from '../App';
import * as systemService from '../services/systemService';
import * as historyService from '../services/historyService';

vi.mock('../services/systemService');
vi.mock('../services/historyService');

function renderWithRoute(initialRoute = '/') {
  return render(
    <ThemeProvider>
      <ToastProvider>
        <MemoryRouter initialEntries={[initialRoute]}>
          <AppShell />
        </MemoryRouter>
      </ToastProvider>
    </ThemeProvider>
  );
}

describe('Application rendering, routing, and responsive navigation', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    systemService.getHealth.mockResolvedValue({
      status: 'degraded',
      api_status: 'online',
      database_status: 'connected',
      model_ready: false,
      model_status_detail: 'Checkpoint not found.',
      inference_device: 'cuda',
      app_version: '1.0.0',
    });
    systemService.getSystemInfo.mockResolvedValue({
      app_name: 'PlantDiseaseAI',
      app_version: '1.0.0',
      model_name: 'AgriVision-CNN',
      num_classes: 38,
      device_type: 'cuda',
      checkpoint_available: false,
      supported_image_formats: ['JPEG', 'JPG', 'PNG', 'WEBP'],
      max_upload_size_bytes: 10485760,
      explanation_available: false,
      explanation_method: 'Grad-CAM',
      explanation_disclaimer: 'Approximate attention only.',
      image_retention_enabled: false,
    });
    historyService.listHistory.mockResolvedValue({
      total: 0,
      limit: 10,
      offset: 0,
      items: [],
    });
  });

  it('renders Landing Page with hero CTA, transparency preview, and desktop/mobile navigation', async () => {
    renderWithRoute('/');

    expect(
      screen.getByRole('heading', { name: /Healthy Plants Start With Early Detection\./i })
    ).toBeInTheDocument();
    expect(screen.getByRole('link', { name: /Detect Plant Disease/i })).toBeInTheDocument();
    expect(screen.getByRole('link', { name: /Explore Diseases/i })).toBeInTheDocument();
    expect(screen.getByLabelText('Primary navigation')).toBeInTheDocument();
    expect(screen.getByLabelText('Mobile bottom navigation')).toBeInTheDocument();

    expect(await screen.findByText(/Inference checkpoint not loaded on backend/i)).toBeInTheDocument();
  });

  it('navigates across Home, Detect Disease, Disease Library, How It Works, Model Transparency, History, and Settings', async () => {
    const user = userEvent.setup();
    renderWithRoute('/');

    await user.click(screen.getAllByRole('link', { name: /Detect Disease/i })[0]);
    expect(await screen.findByRole('heading', { name: 'Plant Disease Detection' })).toBeInTheDocument();

    await user.click(screen.getAllByRole('link', { name: /Disease Library/i })[0]);
    expect(await screen.findByRole('heading', { name: 'Disease Library' })).toBeInTheDocument();

    await user.click(screen.getAllByRole('link', { name: /How It Works/i })[0]);
    expect(await screen.findByRole('heading', { name: 'How FloraGuard AI Works' })).toBeInTheDocument();

    await user.click(screen.getAllByRole('link', { name: /Model Transparency/i })[0]);
    expect(await screen.findByRole('heading', { name: 'Model Transparency' })).toBeInTheDocument();

    await user.click(screen.getAllByRole('link', { name: /Scan History/i })[0]);
    expect(await screen.findByRole('heading', { name: 'Prediction History' })).toBeInTheDocument();

    await user.click(screen.getAllByRole('link', { name: /Application Settings/i })[0]);
    expect(await screen.findByRole('heading', { name: 'Application Settings' })).toBeInTheDocument();
  });

  it('renders NotFound page for unknown routes', async () => {
    renderWithRoute('/non-existent-route');
    expect(await screen.findByRole('heading', { name: 'Page Not Found' })).toBeInTheDocument();
    await waitFor(() => {
      expect(systemService.getHealth).toHaveBeenCalled();
    });
  });

  it('shows backend offline alert on Detection page when health check fails', async () => {
    systemService.getHealth.mockRejectedValue(new Error('Unable to reach backend'));
    renderWithRoute('/detection');

    expect(await screen.findByText('Backend connection offline')).toBeInTheDocument();
  });

  it('toggles mobile navigation drawer with status refresh and closes on Escape', async () => {
    const user = userEvent.setup();
    renderWithRoute('/');

    const toggleBtn = screen.getByRole('button', { name: /Open navigation menu/i });
    expect(toggleBtn).toHaveClass('mobile-menu-toggle');
    expect(toggleBtn).toHaveAttribute('aria-expanded', 'false');

    await user.click(toggleBtn);
    expect(screen.getByRole('button', { name: /Close navigation menu/i })).toHaveAttribute('aria-expanded', 'true');
    expect(screen.getByLabelText('Mobile navigation menu')).toHaveClass('open');

    await user.keyboard('{Escape}');
    expect(screen.getByRole('button', { name: /Open navigation menu/i })).toHaveAttribute('aria-expanded', 'false');
  });
});
