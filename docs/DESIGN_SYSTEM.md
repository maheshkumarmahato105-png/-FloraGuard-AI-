# FloraGuard AI — Design System Specification (Phase 2)

**Platform:** FloraGuard AI — Agricultural Leaf Pathology & Decision Support  
**Design Direction:** Modern Commercial AgTech SaaS · Editorial Botanical Precision · WCAG 2.2 AA Accessible

---

## 1. Color Palette & Semantic Tokens

Centralized in [`frontend/src/styles/tokens.css`](../frontend/src/styles/tokens.css).

### Light Mode (Default Signature Theme)

| Role | Token | Hex / Value | Usage |
| :--- | :--- | :--- | :--- |
| **Primary (Deep Forest Green)** | `--color-primary` | `#1B4332` | Primary CTAs, active navigation state, strong brand accents |
| **Primary Hover** | `--color-primary-hover` | `#143326` | Interactive hover/pressed state for primary buttons |
| **Secondary (Fresh Botanical Green)** | `--color-secondary` | `#2D6A4F` | Secondary highlights, focus rings, icon emphasis, progress bars |
| **Accent (Soft Sage)** | `--color-accent-soft` | `#E3EFE8` | Subtle badges, icon containers, active surface highlights |
| **Accent Border** | `--color-accent-border` | `#B8D4C5` | Soft sage borders around callouts and upload dropzone |
| **Background (Warm Off-White)** | `--bg-canvas` | `#F7F6F2` | Page canvas providing warm organic clarity |
| **Surface (Clean White)** | `--bg-surface` | `#FFFFFF` | Cards, panels, tables, navigation bar |
| **Subtle Surface** | `--bg-surface-subtle` | `#F0EFE9` | Inset callouts, table headers, input backgrounds |
| **Text (Deep Charcoal)** | `--text-main` | `#1A2420` | Headings, body copy, key metrics (>14:1 on `#FFFFFF`) |
| **Secondary Text** | `--text-secondary` | `#4B5852` | Supporting descriptions, subtitles (>6.8:1 on `#FFFFFF`) |
| **Muted Text (Neutral Grey)** | `--text-muted` | `#63706A` | Metadata, captions, timestamps (>4.8:1 on `#FFFFFF`) |
| **Success** | `--status-healthy` | `#1E7A4C` | Healthy leaf badges, connected indicators (bg `#ECF7F1`) |
| **Warning** | `--status-warning` | `#B45309` | Uncertain predictions, quality cautions (bg `#FEF7E6`) |
| **Error** | `--status-danger` | `#B91C1C` | Disease detected alert, invalid/non-plant rejections (bg `#FEF2F2`) |
| **Info** | `--status-info` | `#1D5F8A` | Informational guidance, Grad-CAM notes (bg `#EFF6FB`) |

### Dark Mode (Optional User Preference)
Preserved as an accessible deep botanical slate theme (`#0F1613` canvas, `#16201B` surface, `#40916C` botanical accent, `#F1F5F2` primary text) selectable via Settings or Navbar.

---

## 2. Typography Scale

- **Display & Headings:** `'Plus Jakarta Sans', 'Inter', system-ui, sans-serif` (tight tracking `-0.025em` to `-0.03em`, crisp geometric legibility).
- **Body & UI Controls:** `'Inter', system-ui, -apple-system, sans-serif` (`15px` base, `1.55` line height).
- **Telemetry & IDs:** `'JetBrains Mono', ui-monospace, monospace` (`font-variant-numeric: tabular-nums` for percentages, entropy, margins, and timestamps).

| Level | Size (`clamp` / `rem`) | Weight | Line Height |
| :--- | :--- | :--- | :--- |
| Hero H1 | `clamp(2.1rem, 4vw, 3.25rem)` | `800` | `1.12` |
| Page H1 | `clamp(1.5rem, 2.5vw, 2rem)` | `700` | `1.2` |
| Section H2 | `clamp(1.25rem, 2vw, 1.6rem)` | `700` | `1.25` |
| Card Title H3 | `1.0625rem` (`17px`) | `600` | `1.35` |
| Body | `0.9375rem` (`15px`) | `400–500` | `1.6` |
| Small / Label | `0.8125rem` (`13px`) | `500–600` | `1.45` |

---

## 3. Spacing, Radii & Elevation

- **Spacing Scale (4px / 8px grid):** `4px`, `8px`, `12px`, `16px`, `20px`, `24px`, `32px`, `48px`, `64px`.
- **Container Max Width:** `1200px` centered with responsive horizontal padding (`16px` mobile → `24px` tablet → `32px` desktop).
- **Border Radii:** `6px` (`--radius-xs`), `8px` (`--radius-sm`), `12px` (`--radius-md`), `16px` (`--radius-lg`), `20px` (`--radius-xl`), `9999px` (`--radius-full`).
- **Elevation:** Crisp `1px solid var(--border-color)` hairline borders paired with restrained warm ambient shadows (`--shadow-sm`, `--shadow-md`, `--shadow-lg`)—no heavy neon glows or decorative glass blurs.

---

## 4. Reusable Component Library

| Component | Location | Responsibility |
| :--- | :--- | :--- |
| `Navbar` | `components/layout/Navbar.jsx` | Sticky responsive header with FloraGuard AI SVG brand mark, primary links (`Home`, `Detect Disease`, `Disease Library`, `How It Works`, `Model Transparency`), History shortcut, live backend indicator, and accessible mobile drawer |
| `Footer` | `components/layout/Footer.jsx` | Structured site footer with product links, model transparency & scientific disclaimer, and system metadata |
| `MobileNavigation` | `components/layout/MobileNavigation.jsx` | Thumb-friendly bottom tab bar on `<768px` (`Home`, `Detect`, `Library`, `Transparency`, `History`) |
| `PageContainer` | `components/layout/PageContainer.jsx` | Consistent page header, breadcrumbs/actions, and `<main id="main-content">` landmark |
| `StatusIndicator` | `components/common/StatusIndicator.jsx` | Semantic status pill (`healthy`, `warning`, `danger`, `info`, `neutral`) with dot & high-contrast label |
| `ImageUploader` | `components/detection/ImageUploader.jsx` | Drag-and-drop zone, Browse button, format & size badges, client-side validation |
| `CameraCapture` | `components/detection/CameraCapture.jsx` | Opt-in rear/front camera viewfinder with strict track cleanup and upload fallback |
| `ImagePreview` | `components/detection/ImagePreview.jsx` | Uploaded leaf preview, dimensions/size metadata, Replace/Retake/Remove actions |
| `DetectionProgress` | `components/detection/DetectionProgress.jsx` | Honest real-state upload & backend inference progress bar with Cancel support |
| `PredictionCard` | `components/results/PredictionCard.jsx` | Handles all 8 prediction/rejection states clearly without false diagnoses |
| `ConfidenceDisplay` | `components/results/ConfidenceDisplay.jsx` | Calibrated confidence meter + Shannon entropy + top-2 margin telemetry |
| `TopPredictions` | `components/results/TopPredictions.jsx` | Ranked Top-3 candidate probabilities bar chart |
| `GradCAMViewer` | `components/results/GradCAMViewer.jsx` | Original / Overlay / Heatmap tabs + zoom modal with approximate-attention disclaimer |
| `DiseaseInformation` | `components/results/DiseaseInformation.jsx` | Symptoms, prevention, treatment, and recommended next steps with disclaimer |
| `DiseaseCard` | `components/diseases/DiseaseCard.jsx` | Disease Library card showing crop, pathogen/category, healthy/disease status, and quick summary |
| `DiseaseDetailModal` | `components/diseases/DiseaseDetailModal.jsx` | Accessible modal displaying full verified symptoms, prevention, and treatment guidance |
| `ConfirmModal`, `EmptyState`, `ErrorMessage`, `LoadingSpinner`, `ToastContainer` | `components/common/` | Standardized feedback, confirmation, loading, and error recovery primitives |

---

## 5. Responsive & Accessibility Standards

- **Target Viewports:** `360px`, `390px`, `768px`, `1024px`, `1440px`, `1920px`.
- **No Horizontal Overflow:** `overflow-x: clip`, fluid grids (`minmax(0, 1fr)`), responsive tables converting to card lists under `768px`.
- **WCAG 2.2 AA:**
  - Skip-to-main-content link, single `<h1>` per page, semantic `<header>`, `<nav>`, `<main>`, `<section>`, `<footer>`.
  - Minimum `44px` interactive height on touch devices.
  - Distinct `:focus-visible` outline (`2px solid var(--color-secondary)`, `2px` offset).
  - Keyboard-accessible dropzone, tabs, accordions, and Escape-dismissible modals.
  - `@media (prefers-reduced-motion: reduce)` disables non-essential transitions and animations.
