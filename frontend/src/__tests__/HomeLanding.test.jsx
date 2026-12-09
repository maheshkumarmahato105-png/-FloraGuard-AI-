import { describe, expect, it } from 'vitest';
import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter } from 'react-router-dom';
import { Home } from '../pages/Home';

describe('Apple-inspired Landing Page & Interactive Specimen Stage', () => {
  it('switches active hero specimen cleanly when tabs are clicked and renders honest benchmarks', async () => {
    const user = userEvent.setup();
    render(
      <MemoryRouter>
        <Home healthState={{ health: { model_ready: true }, loading: false }} />
      </MemoryRouter>
    );

    expect(
      screen.getByRole('heading', { name: /Healthy Plants Start With Early Detection\./i })
    ).toBeInTheDocument();

    // Initial HUD shows Healthy Foliage
    expect(screen.getByText(/Healthy Foliage · Tomato Reference/i)).toBeInTheDocument();

    // Switch to Late Blight specimen tab
    const lateBlightTab = screen.getByRole('tab', { name: /Late Blight/i });
    await user.click(lateBlightTab);
    expect(lateBlightTab).toHaveAttribute('aria-selected', 'true');
    expect(screen.getByText(/Late Blight · Potato \(P\. infestans\)/i)).toBeInTheDocument();

    // Switch to Common Rust specimen tab
    const rustTab = screen.getByRole('tab', { name: /Common Rust/i });
    await user.click(rustTab);
    expect(rustTab).toHaveAttribute('aria-selected', 'true');
    expect(screen.getByText(/Common Rust · Corn \(Puccinia sorghi\)/i)).toBeInTheDocument();

    // Real benchmark metrics & disclaimer preserved honestly
    expect(screen.getAllByText('97.14%').length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText('29.66%').length).toBeGreaterThanOrEqual(1);
    expect(
      screen.getByText(/Controlled lab accuracy does not guarantee equivalent real-world field performance\./i)
    ).toBeInTheDocument();

    // Closing CTA links to /detection cleanly
    expect(screen.getByRole('link', { name: /Start Leaf Detection/i })).toHaveAttribute(
      'href',
      '/detection'
    );
  });
});
