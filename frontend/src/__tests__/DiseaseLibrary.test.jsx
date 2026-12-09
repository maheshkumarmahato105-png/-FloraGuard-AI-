import { describe, expect, it } from 'vitest';
import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter } from 'react-router-dom';
import DiseaseLibrary from '../pages/DiseaseLibrary';
import ModelTransparency from '../pages/ModelTransparency';
import { DISEASE_CATALOG, SUPPORTED_SPECIES } from '../data/diseases';

describe('DiseaseLibrary & ModelTransparency', () => {
  it('displays all 38 verified classes across 14 species and filters cleanly with empty state', async () => {
    const user = userEvent.setup();
    render(
      <MemoryRouter>
        <DiseaseLibrary />
      </MemoryRouter>
    );

    expect(DISEASE_CATALOG).toHaveLength(38);
    expect(SUPPORTED_SPECIES).toHaveLength(14);
    expect(screen.getByText(/Showing 38 of 38 supported classes/i)).toBeInTheDocument();

    // Filter by species
    await user.selectOptions(screen.getByLabelText(/Plant species/i), 'Potato');
    expect(screen.getByText(/Showing 3 of 38 supported classes/i)).toBeInTheDocument();

    // Search for a non-existent keyword -> helpful empty state
    const searchInput = screen.getByLabelText(/Search diseases/i);
    await user.type(searchInput, 'xyznonexistentdisease');
    expect(screen.getByText('No matching plant conditions found')).toBeInTheDocument();

    // Reset filters
    await user.click(screen.getByRole('button', { name: /Clear All Filters/i }));
    expect(screen.getByText(/Showing 38 of 38 supported classes/i)).toBeInTheDocument();
  });

  it('opens verified disease detail modal on card click', async () => {
    const user = userEvent.setup();
    render(
      <MemoryRouter>
        <DiseaseLibrary />
      </MemoryRouter>
    );

    await user.selectOptions(screen.getByLabelText(/Plant species/i), 'Apple');
    const detailButtons = screen.getAllByRole('button', { name: /View Symptoms & Care/i });
    await user.click(detailButtons[0]);

    expect(screen.getByRole('dialog')).toBeInTheDocument();
    expect(screen.getByRole('heading', { name: /Visual Signs & Symptoms/i })).toBeInTheDocument();
    expect(screen.getByRole('heading', { name: /Prevention Practices/i })).toBeInTheDocument();
  });

  it('renders verified Model Transparency metrics and lab-to-field domain gap disclosure', () => {
    render(
      <MemoryRouter>
        <ModelTransparency />
      </MemoryRouter>
    );

    expect(screen.getByRole('heading', { name: 'Model Transparency' })).toBeInTheDocument();
    expect(screen.getByText(/Laboratory Accuracy Does Not Guarantee Real-World Field Performance/i)).toBeInTheDocument();
    expect(screen.getAllByText(/97\.14%/).length).toBeGreaterThan(0);
    expect(screen.getAllByText(/29\.66%/).length).toBeGreaterThan(0);
  });
});
