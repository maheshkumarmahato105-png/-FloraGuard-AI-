import { describe, expect, it, vi, beforeEach } from 'vitest';
import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import { ThemeProvider } from '../context/ThemeContext';
import { ToastProvider } from '../context/ToastContext';
import Results from '../pages/Results';
import * as historyService from '../services/historyService';

vi.mock('../services/historyService');

function renderResultsWithState(requestId, state) {
  return render(
    <ThemeProvider>
      <ToastProvider>
        <MemoryRouter initialEntries={[{ pathname: `/results/${requestId}`, state }]}>
          <Routes>
            <Route path="/results/:requestId" element={<Results />} />
          </Routes>
        </MemoryRouter>
      </ToastProvider>
    </ThemeProvider>
  );
}

describe('Results page — accepted vs uncertain predictions & XAI disclaimers (mocked data)', () => {
  it('renders successful prediction with top-3, disease guidance, and Grad-CAM attention disclaimers', async () => {
    const user = userEvent.setup();
    const mockSuccess = {
      request_id: 'req-success-1',
      status: 'success',
      message: null,
      prediction: {
        class_name: 'Potato___Late_blight',
        display_name: 'Potato — Late blight',
        plant_name: 'Potato',
        disease_name: 'Late blight',
        confidence: 0.912,
        is_healthy: false,
        top_predictions: [
          {
            class_name: 'Potato___Late_blight',
            display_name: 'Potato — Late blight',
            plant_name: 'Potato',
            disease_name: 'Late blight',
            is_healthy: false,
            confidence: 0.912,
          },
          {
            class_name: 'Potato___Early_blight',
            display_name: 'Potato — Early blight',
            plant_name: 'Potato',
            disease_name: 'Early blight',
            is_healthy: false,
            confidence: 0.064,
          },
          {
            class_name: 'Potato___healthy',
            display_name: 'Potato — Healthy',
            plant_name: 'Potato',
            disease_name: 'Healthy',
            is_healthy: true,
            confidence: 0.024,
          },
        ],
      },
      uncertainty: {
        entropy: 0.342,
        margin: 0.848,
        max_probability: 0.912,
        is_uncertain: false,
        rejection_reasons: [],
      },
      explanation: {
        available: true,
        requested: true,
        method: 'Grad-CAM',
        heatmap_url: '/api/v1/explanations/req-success-1_heatmap.png',
        overlay_url: '/api/v1/explanations/req-success-1_overlay.png',
        note: 'Grad-CAM highlights approximate AI attention regions and is NOT a verified pixel-level disease segmentation mask.',
      },
      disease_information: {
        disease_name: 'Late blight',
        affected_plant: 'Potato',
        is_healthy: false,
        summary: 'Water-soaked dark lesions caused by Phytophthora infestans.',
        symptoms: ['Dark water-soaked lesions along leaf margins'],
        prevention: ['Use certified disease-free seed tubers'],
        treatment: ['Remove heavily infected foliage and consult local agronomy guidance'],
        disclaimer: 'General educational information only.',
      },
      model_name: 'AgriVision-CNN',
      checkpoint_id: 'best_model',
      inference_device: 'cuda',
      created_at: '2026-11-18T12:15:00Z',
    };

    renderResultsWithState('req-success-1', {
      predictionPayload: mockSuccess,
      previewDataUrl: 'data:image/png;base64,iVBORw0KGgo=',
    });

    expect(screen.getByRole('heading', { name: 'Potato — Late blight' })).toBeInTheDocument();
    expect(screen.getByText('Disease Detected')).toBeInTheDocument();
    expect(screen.getAllByText('91.2%').length).toBeGreaterThan(0);
    expect(screen.getByText('Top 3 Predictions')).toBeInTheDocument();
    expect(screen.getByText('Dark water-soaked lesions along leaf margins')).toBeInTheDocument();
    expect(screen.getByText('Remove heavily infected foliage and consult local agronomy guidance')).toBeInTheDocument();
    expect(screen.getByText(/NOT a verified pixel-level disease segmentation mask/i)).toBeInTheDocument();
    expect(screen.getAllByText(/approximate AI attention region/i).length).toBeGreaterThan(0);

    // Switch Grad-CAM tab to Heatmap
    await user.click(screen.getByRole('tab', { name: 'Grad-CAM Heatmap' }));
    expect(screen.getByAltText('Grad-CAM Heatmap view of plant leaf analysis')).toBeInTheDocument();
  });

  it('renders uncertain prediction warning WITHOUT unverified diagnosis or treatment guidance', () => {
    const mockUncertain = {
      request_id: 'req-uncertain-2',
      status: 'uncertain',
      message: 'Confidence below safety threshold (0.41 < 0.60).',
      prediction: null,
      uncertainty: {
        entropy: 2.15,
        margin: 0.04,
        max_probability: 0.41,
        is_uncertain: true,
        rejection_reasons: ['Confidence below threshold', 'High predictive entropy'],
      },
      explanation: null,
      disease_information: null,
      model_name: 'AgriVision-CNN',
      checkpoint_id: 'best_model',
      inference_device: 'cuda',
      created_at: '2026-11-18T12:20:00Z',
    };

    renderResultsWithState('req-uncertain-2', {
      predictionPayload: mockUncertain,
      previewDataUrl: 'data:image/png;base64,iVBORw0KGgo=',
    });

    expect(screen.getByText(/Uncertain Prediction — Manual Review Recommended/i)).toBeInTheDocument();
    expect(screen.getByText(/consult a qualified agricultural extension specialist/i)).toBeInTheDocument();
    expect(screen.queryByText('Treatment Guidance')).not.toBeInTheDocument();
    expect(screen.queryByText(/Top \d+ Predictions/i)).not.toBeInTheDocument();
  });

  it('keeps prediction intact and reports Grad-CAM unavailable when explanation fails', () => {
    const mockNoExplanation = {
      request_id: 'req-no-xai-3',
      status: 'success',
      message: null,
      prediction: {
        class_name: 'Corn___healthy',
        display_name: 'Corn — Healthy',
        plant_name: 'Corn',
        disease_name: 'Healthy',
        confidence: 0.981,
        is_healthy: true,
        top_predictions: [],
      },
      uncertainty: {
        entropy: 0.08,
        margin: 0.96,
        max_probability: 0.981,
        is_uncertain: false,
        rejection_reasons: [],
      },
      explanation: {
        available: false,
        requested: true,
        method: 'Grad-CAM',
        heatmap_url: null,
        overlay_url: null,
      },
      disease_information: null,
      model_name: 'AgriVision-CNN',
      checkpoint_id: 'best_model',
      inference_device: 'cpu',
      created_at: '2026-11-18T12:22:00Z',
    };

    renderResultsWithState('req-no-xai-3', { predictionPayload: mockNoExplanation });

    expect(screen.getByRole('heading', { name: 'Corn — Healthy' })).toBeInTheDocument();
    expect(screen.getByText('Grad-CAM explanation unavailable')).toBeInTheDocument();
  });

  it('loads persisted record and disease_information directly via history API when reopened', async () => {
    historyService.getHistoryRecord.mockResolvedValue({
      request_id: 'req-reopen-4',
      created_at: '2026-11-18T12:30:00Z',
      status: 'success',
      predicted_class: 'tomato__early_blight',
      is_healthy: false,
      confidence: 0.94,
      top_predictions: [
        {
          class_name: 'tomato__early_blight',
          display_name: 'Tomato — Early Blight',
          plant_name: 'Tomato',
          disease_name: 'Early Blight',
          is_healthy: false,
          confidence: 0.94,
        },
      ],
      entropy: 0.21,
      margin: 0.87,
      is_uncertain: false,
      rejection_reason: null,
      model_name: 'agrivision_cnn',
      checkpoint_id: 'ckpt-test',
      image_id: 'img-test',
      explanation_available: false,
      explanation_method: null,
      heatmap_url: null,
      overlay_url: null,
      disease_information: {
        disease_name: 'Early Blight',
        affected_plant: 'Tomato',
        is_healthy: false,
        summary: 'Common fungal disease caused by Alternaria solani.',
        symptoms: ['Brown-to-black circular spots showing concentric target rings.'],
        prevention: ['Stake/prune lower leaves near soil.'],
        treatment: ['Remove severely infected lower leaves promptly.'],
        disclaimer: 'General educational information only.',
      },
    });

    renderResultsWithState('req-reopen-4', null);

    expect(await screen.findByRole('heading', { name: 'Tomato — Early Blight' })).toBeInTheDocument();
    expect(screen.getByText('Brown-to-black circular spots showing concentric target rings.')).toBeInTheDocument();
    expect(screen.getByText('Remove severely infected lower leaves promptly.')).toBeInTheDocument();
  });

  it('displays clear service error and does NOT fabricate Tomato Early Blight when history record lookup fails', async () => {
    historyService.getHistoryRecord.mockRejectedValue(
      new Error("We couldn't analyze this image because the diagnosis service is unavailable. Please try again.")
    );

    renderResultsWithState('FLORA-DIAG-999999', null);

    expect(
      await screen.findByText("We couldn't analyze this image because the diagnosis service is unavailable. Please try again.")
    ).toBeInTheDocument();
    expect(screen.queryByText('Tomato — Early Blight')).not.toBeInTheDocument();
    expect(screen.queryByText('Disease Detected')).not.toBeInTheDocument();
    expect(screen.queryByText('Healthy Plant')).not.toBeInTheDocument();
  });

  it('renders accepted healthy prediction without disease treatment instructions', () => {
    const mockHealthy = {
      request_id: 'req-healthy-5',
      status: 'healthy',
      message: null,
      prediction: {
        class_name: 'tomato__healthy',
        display_name: 'Tomato — Healthy',
        plant_name: 'Tomato',
        disease_name: 'Healthy',
        confidence: 0.964,
        is_healthy: true,
        top_predictions: [
          {
            class_name: 'tomato__healthy',
            display_name: 'Tomato — Healthy',
            plant_name: 'Tomato',
            disease_name: 'Healthy',
            is_healthy: true,
            confidence: 0.964,
          },
        ],
      },
      uncertainty: {
        entropy: 0.14,
        margin: 0.93,
        max_probability: 0.964,
        is_uncertain: false,
        rejection_reasons: [],
      },
      explanation: { available: false, requested: false, method: 'Grad-CAM' },
      disease_information: {
        disease_name: 'Healthy',
        affected_plant: 'Tomato',
        is_healthy: true,
        summary: 'The Tomato leaf shows uniform green coloration.',
        symptoms: ['Consistent healthy green coloration across the leaf blade.'],
        prevention: ['Continue balanced root-zone watering.'],
        treatment: ['No disease intervention required; continue preventive cultural practices.'],
        disclaimer: 'Educational guidance only.',
      },
      model_name: 'agrivision_cnn',
      checkpoint_id: 'ckpt-healthy',
      inference_device: 'cpu',
      created_at: '2026-12-08T10:00:00Z',
    };

    renderResultsWithState('req-healthy-5', { predictionPayload: mockHealthy });

    expect(screen.getByRole('heading', { name: 'Tomato — Healthy' })).toBeInTheDocument();
    expect(screen.getByText('Healthy Plant')).toBeInTheDocument();
    expect(screen.getByText('Healthy Visual Indicators')).toBeInTheDocument();
    expect(screen.queryByText('Treatment Guidance')).not.toBeInTheDocument();
  });

  it('renders explicit rejection cards for non_plant, poor_image_quality, leaf_verification_unavailable, and unsupported_plant states', () => {
    const baseRejection = {
      prediction: null,
      uncertainty: {
        entropy: 0.0,
        margin: 0.0,
        max_probability: 0.0,
        is_uncertain: true,
        rejection_reasons: ['Pre-inference check triggered'],
      },
      explanation: null,
      disease_information: null,
      model_name: 'agrivision_cnn',
      checkpoint_id: 'ckpt-test',
      inference_device: 'cpu',
      created_at: '2026-12-08T10:05:00Z',
    };

    const cases = [
      { status: 'non_plant', expectedHeading: 'Non-Plant Image Detected — Analysis Stopped' },
      { status: 'poor_image_quality', expectedHeading: 'Poor Image Quality — Retake Recommended' },
      { status: 'leaf_verification_unavailable', expectedHeading: 'Leaf Verification Unavailable' },
      { status: 'unsupported_plant', expectedHeading: 'Unsupported Plant Species' },
    ];

    for (const { status, expectedHeading } of cases) {
      const view = renderResultsWithState(`req-${status}`, {
        predictionPayload: { ...baseRejection, request_id: `req-${status}`, status },
      });
      expect(screen.getByText(expectedHeading)).toBeInTheDocument();
      expect(screen.queryByText('Top 3 Predictions')).not.toBeInTheDocument();
      view.unmount();
    }
  });

  it('renders top-3 leading possibilities, advisory disease info, and OOD/moderate states cleanly', () => {
    const oodUncertainWithCandidates = {
      request_id: 'req-ood-candidates-1',
      status: 'uncertain',
      message:
        'Low reliability / out-of-domain signal or mixed species candidates detected. Treat the possibilities below strictly as unreliable hypotheses — NOT a confirmed diagnosis.',
      prediction: {
        class_name: 'strawberry__leaf_scorch',
        display_name: 'Strawberry — Leaf Scorch',
        plant_name: 'Strawberry',
        disease_name: 'Leaf Scorch',
        confidence: 0.7898,
        is_healthy: false,
        top_predictions: [
          {
            class_name: 'strawberry__leaf_scorch',
            display_name: 'Strawberry — Leaf Scorch',
            plant_name: 'Strawberry',
            disease_name: 'Leaf Scorch',
            is_healthy: false,
            confidence: 0.7898,
          },
          {
            class_name: 'grape__leaf_blight_isariopsis',
            display_name: 'Grape — Leaf Blight',
            plant_name: 'Grape',
            disease_name: 'Leaf Blight',
            is_healthy: false,
            confidence: 0.121,
          },
          {
            class_name: 'squash__powdery_mildew',
            display_name: 'Squash — Powdery Mildew',
            plant_name: 'Squash',
            disease_name: 'Powdery Mildew',
            is_healthy: false,
            confidence: 0.032,
          },
        ],
      },
      uncertainty: {
        entropy: 0.58,
        margin: 0.668,
        max_probability: 0.7898,
        is_uncertain: true,
        confidence_tier: 'ood_unreliable',
        ood_detected: true,
        max_logit: -0.17,
        energy: 0.09,
        species_consistent: false,
        rejection_reasons: ['Peak feature activation below in-domain envelope.'],
      },
      explanation: null,
      disease_information: {
        disease_name: 'Leaf Scorch',
        affected_plant: 'Strawberry',
        is_healthy: false,
        summary: 'Fungal foliage condition.',
        symptoms: ['Purplish spots coalescing along margins.'],
        prevention: ['Avoid overhead irrigation.'],
        treatment: ['Verify symptoms before applying any management.'],
        advisory_only: true,
        disclaimer: 'Advisory only.',
      },
      model_name: 'agrivision_cnn',
      checkpoint_id: 'ckpt-test',
      inference_device: 'cuda',
      created_at: '2026-12-08T10:15:00Z',
    };

    const view1 = renderResultsWithState('req-ood-candidates-1', {
      predictionPayload: oodUncertainWithCandidates,
    });
    expect(screen.getByText(/Unreliable Possibilities — Do Not Treat as Confirmed Diagnosis/i)).toBeInTheDocument();
    expect(screen.getByText(/Unreliable Candidate Possibilities \(Top 3\)/i)).toBeInTheDocument();
    expect(screen.getByText(/Advisory Reference Only — Unconfirmed Candidate/i)).toBeInTheDocument();
    expect(screen.getByText(/Treatment Advisory \(Verify Symptoms First\)/i)).toBeInTheDocument();
    expect(screen.getByText(/Independently Tested Model Accuracy/i)).toBeInTheDocument();
    view1.unmount();

    const moderateScan = {
      ...oodUncertainWithCandidates,
      request_id: 'req-moderate-1',
      status: 'disease_detected',
      message: 'Moderate AI confidence: compare top-3 possibilities carefully.',
      uncertainty: {
        entropy: 0.85,
        margin: 0.25,
        max_probability: 0.72,
        is_uncertain: false,
        confidence_tier: 'moderate',
        ood_detected: false,
        max_logit: 4.5,
        energy: -4.8,
        species_consistent: true,
        rejection_reasons: [],
      },
      disease_information: {
        ...oodUncertainWithCandidates.disease_information,
        advisory_only: false,
      },
    };
    const view2 = renderResultsWithState('req-moderate-1', {
      predictionPayload: moderateScan,
    });
    expect(screen.getAllByText(/Moderate Confidence/i).length).toBeGreaterThan(0);
    expect(screen.getByText('Top 3 Predictions')).toBeInTheDocument();
    view2.unmount();
  });
});
