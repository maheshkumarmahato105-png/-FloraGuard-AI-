/**
 * FloraGuard AI — Verified 38-Class Plant Disease Knowledge Base & Model Transparency Reference
 *
 * Canonical classes match `ml/configs/class_mapping.yaml` and
 * `backend/app/services/disease_information_service.py` 1-to-1 (38 classes across 14 plant species).
 * No unverified classes, severity percentages, or chemical dosage prescriptions are fabricated.
 */

export const EDUCATIONAL_DISCLAIMER =
  'General educational information only — not a professional agricultural diagnosis. Consult a certified agronomist or local agricultural extension service before applying treatments.';

function makeHealthyEntry(id, plant, extraImage = null) {
  return {
    id,
    canonicalClass: id,
    plant,
    disease: 'Healthy',
    isHealthy: true,
    category: 'Healthy Foliage',
    image: extraImage,
    summary: `The ${plant} leaf shows uniform green coloration without prominent visible lesions or chlorosis.`,
    symptoms: [
      'Consistent healthy green coloration across the leaf blade.',
      'Intact leaf margins with no visible necrotic spots, powdery film, or mosaic distortion.',
    ],
    prevention: [
      'Continue balanced root-zone watering and avoid prolonged overhead leaf wetness.',
      'Maintain good airflow through appropriate plant spacing and seasonal sanitation.',
      'Inspect both upper and lower leaf surfaces periodically for early stress signs.',
    ],
    treatment: [
      'No disease intervention required; continue preventive cultural practices.',
    ],
  };
}

export const DISEASE_CATALOG = [
  {
    id: 'apple__apple_scab',
    canonicalClass: 'apple__apple_scab',
    plant: 'Apple',
    disease: 'Apple Scab',
    isHealthy: false,
    category: 'Fungal (Venturia inaequalis)',
    image: null,
    summary: 'Fungal leaf and fruit disease associated with Venturia inaequalis in cool, wet spring conditions.',
    symptoms: [
      'Olive-green to dark brown velvety lesions on leaves.',
      'Leaf curling, distortion, and early defoliation.',
    ],
    prevention: [
      'Rake and remove fallen leaves in autumn.',
      'Prune canopy to improve airflow and speed drying.',
      'Prefer scab-resistant cultivars when replanting.',
    ],
    treatment: [
      'Prune heavily affected shoots where practical.',
      'Consult local orchard extension guidance for appropriate protective management programs.',
    ],
  },
  {
    id: 'apple__black_rot',
    canonicalClass: 'apple__black_rot',
    plant: 'Apple',
    disease: 'Black Rot',
    isHealthy: false,
    category: 'Fungal (Botryosphaeria obtusa)',
    image: null,
    summary: "Fungal infection caused by Botryosphaeria obtusa causing characteristic 'frog-eye' leaf spots.",
    symptoms: [
      "Circular tan-centered lesions ringed by purple borders ('frog-eye' spots).",
      'Yellowing and premature drop of heavily spotted leaves.',
    ],
    prevention: [
      'Remove dead wood, limb cankers, and mummified fruit during dormancy.',
      'Sanitize pruning tools between cuts.',
    ],
    treatment: [
      'Eliminate overwintering inoculum sources in the orchard.',
      'Consult local agricultural extension specialists for integrated orchard control.',
    ],
  },
  {
    id: 'apple__cedar_apple_rust',
    canonicalClass: 'apple__cedar_apple_rust',
    plant: 'Apple',
    disease: 'Cedar Apple Rust',
    isHealthy: false,
    category: 'Fungal (Gymnosporangium)',
    image: null,
    summary: 'Heteroecious fungal disease alternating between cedar/juniper hosts and apple foliage.',
    symptoms: [
      'Bright yellow-orange spots on upper leaf surfaces.',
      'Small dark specks inside orange spots and raised structures on leaf undersides.',
    ],
    prevention: [
      'Select rust-resistant apple varieties.',
      'Maintain canopy airflow and monitor nearby junipers for spring galls.',
    ],
    treatment: [
      'Follow local extension timing guidance for preventive spring management.',
      'Remove severely affected non-essential twigs if localized.',
    ],
  },
  makeHealthyEntry('apple__healthy', 'Apple'),
  makeHealthyEntry('blueberry__healthy', 'Blueberry'),
  makeHealthyEntry('cherry__healthy', 'Cherry'),
  {
    id: 'cherry__powdery_mildew',
    canonicalClass: 'cherry__powdery_mildew',
    plant: 'Cherry',
    disease: 'Powdery Mildew',
    isHealthy: false,
    category: 'Fungal (Podosphaera clandestina)',
    image: null,
    summary: 'Fungal foliage disease (Podosphaera clandestina) producing powdery white growth on young shoots and leaves.',
    symptoms: [
      'White powdery patches on leaf undersides and upper surfaces.',
      'Upward curling and puckering of young leaves.',
    ],
    prevention: [
      'Prune to increase sunlight penetration and airflow.',
      'Avoid excessive nitrogen fertilization that drives overly succulent growth.',
    ],
    treatment: [
      'Remove infected water sprouts and suckers.',
      'Consult local tree-fruit extension recommendations for labeled mildew management.',
    ],
  },
  {
    id: 'corn__cercospora_gray_leaf_spot',
    canonicalClass: 'corn__cercospora_gray_leaf_spot',
    plant: 'Corn (Maize)',
    disease: 'Cercospora Leaf Spot (Gray Leaf Spot)',
    isHealthy: false,
    category: 'Fungal (Cercospora zeae-maydis)',
    image: null,
    summary: 'Fungal foliar disease caused by Cercospora zeae-maydis favored by warm, humid conditions.',
    symptoms: [
      'Narrow rectangular gray-tan lesions constrained by parallel leaf veins.',
      'Lesions coalesce on lower leaves and progress upward.',
    ],
    prevention: [
      'Rotate corn with non-host crops.',
      'Select hybrids rated for strong gray leaf spot tolerance.',
      'Manage surface crop residue.',
    ],
    treatment: [
      'Scout prior to tasseling and consult local agronomy extension thresholds before any foliar intervention.',
    ],
  },
  {
    id: 'corn__common_rust',
    canonicalClass: 'corn__common_rust',
    plant: 'Corn (Maize)',
    disease: 'Common Rust',
    isHealthy: false,
    category: 'Fungal (Puccinia sorghi)',
    image: '/assets/images/corn_rust.png',
    summary: 'Fungal disease caused by Puccinia sorghi producing powdery rust pustules on both leaf surfaces.',
    symptoms: [
      'Small elongated cinnamon-brown to brick-red pustules on upper and lower leaves.',
      'Yellowing around dense pustule clusters.',
    ],
    prevention: [
      'Use rust-tolerant corn hybrids.',
      'Plant within recommended regional planting windows.',
    ],
    treatment: [
      'Monitor progression relative to growth stage and consult local extension specialists for economic thresholds.',
    ],
  },
  makeHealthyEntry('corn__healthy', 'Corn (Maize)'),
  {
    id: 'corn__northern_leaf_blight',
    canonicalClass: 'corn__northern_leaf_blight',
    plant: 'Corn (Maize)',
    disease: 'Northern Leaf Blight',
    isHealthy: false,
    category: 'Fungal (Exserohilum turcicum)',
    image: null,
    summary: 'Fungal disease caused by Exserohilum turcicum characterized by large cigar-shaped lesions.',
    symptoms: [
      "Long elliptical gray-green to tan ('cigar-shaped') leaf lesions.",
      'Dark sporulation in lesion centers under humid weather.',
    ],
    prevention: [
      'Plant resistant hybrids and practice multi-crop rotation.',
      'Manage infected crop debris after harvest.',
    ],
    treatment: [
      'Scout ear-leaf proximity around tasseling and consult local extension advisors for management options.',
    ],
  },
  {
    id: 'grape__black_rot',
    canonicalClass: 'grape__black_rot',
    plant: 'Grape',
    disease: 'Black Rot',
    isHealthy: false,
    category: 'Fungal (Guignardia bidwellii)',
    image: null,
    summary: 'Fungal vineyard disease (Guignardia bidwellii) affecting leaves, shoots, and berries.',
    symptoms: [
      'Circular tan-brown leaf lesions with dark margins and pinpoint black fruiting bodies.',
      'Shriveled dark berry mummies on clusters.',
    ],
    prevention: [
      'Remove mummified fruit and diseased canes during dormant pruning.',
      'Open trellis canopy for airflow and sunlight.',
    ],
    treatment: [
      'Practice strict vineyard sanitation and consult regional viticulture extension guides for seasonal management.',
    ],
  },
  {
    id: 'grape__esca_black_measles',
    canonicalClass: 'grape__esca_black_measles',
    plant: 'Grape',
    disease: 'Esca (Black Measles)',
    isHealthy: false,
    category: 'Fungal Trunk Complex',
    image: null,
    summary: "Complex fungal trunk disease causing characteristic interveinal 'tiger-stripe' leaf scorching.",
    symptoms: [
      'Interveinal yellowing or reddish-brown scorching creating a tiger-stripe pattern.',
      'Marginal leaf drying under heat or water stress.',
    ],
    prevention: [
      'Prune late in dormancy during dry conditions.',
      'Protect large pruning wounds and remove dead wood.',
    ],
    treatment: [
      'Foliar sprays do not cure internal trunk infection; consult viticulture extension specialists regarding remedial trunk renewal.',
    ],
  },
  makeHealthyEntry('grape__healthy', 'Grape'),
  {
    id: 'grape__leaf_blight_isariopsis',
    canonicalClass: 'grape__leaf_blight_isariopsis',
    plant: 'Grape',
    disease: 'Leaf Blight (Isariopsis Leaf Spot)',
    isHealthy: false,
    category: 'Fungal (Pseudocercospora vitis)',
    image: null,
    summary: 'Late-season fungal leaf disease (Pseudocercospora vitis) producing dark irregular blotches.',
    symptoms: [
      'Irregular dark brown necrotic patches often ringed by yellowing.',
      'Premature defoliation of mature canopy leaves.',
    ],
    prevention: [
      'Clear fallen leaf litter after harvest.',
      'Use drip irrigation and maintain open vine canopies.',
    ],
    treatment: [
      'Consult local viticulture extension guidance if early outbreaks threaten canopy health.',
    ],
  },
  {
    id: 'orange__huanglongbing_citrus_greening',
    canonicalClass: 'orange__huanglongbing_citrus_greening',
    plant: 'Orange (Citrus)',
    disease: 'Huanglongbing (Citrus Greening)',
    isHealthy: false,
    category: 'Bacterial (Phloem-limited)',
    image: null,
    summary: 'Serious phloem-limited bacterial disease vectored by the Asian citrus psyllid.',
    symptoms: [
      'Asymmetric blotchy yellow mottling across leaf veins.',
      'Thickened leathery leaves and misshapen bitter fruit.',
    ],
    prevention: [
      'Plant only certified disease-free nursery stock.',
      'Monitor and manage psyllid vectors strictly; respect quarantine zones.',
    ],
    treatment: [
      'No cure currently exists; report suspected cases to local agricultural authorities for official confirmatory testing and guidance.',
    ],
  },
  {
    id: 'peach__bacterial_spot',
    canonicalClass: 'peach__bacterial_spot',
    plant: 'Peach',
    disease: 'Bacterial Spot',
    isHealthy: false,
    category: 'Bacterial (Xanthomonas)',
    image: null,
    summary: 'Bacterial foliage and fruit disease (Xanthomonas arboricola pv. pruni).',
    symptoms: [
      "Angular dark water-soaked leaf spots that drop out leaving ragged 'shot-holes'.",
      'Yellowing and early leaf drop.',
    ],
    prevention: [
      'Plant resistant peach cultivars and establish windbreaks on exposed sandy sites.',
      'Avoid excessive nitrogen.',
    ],
    treatment: [
      'Consult local stone-fruit extension guidance for dormant and seasonal orchard management.',
    ],
  },
  makeHealthyEntry('peach__healthy', 'Peach'),
  {
    id: 'pepper_bell__bacterial_spot',
    canonicalClass: 'pepper_bell__bacterial_spot',
    plant: 'Pepper (Bell)',
    disease: 'Bacterial Spot',
    isHealthy: false,
    category: 'Bacterial (Xanthomonas spp.)',
    image: null,
    summary: 'Bacterial disease caused by Xanthomonas spp. spread rapidly by rain splash and overhead irrigation.',
    symptoms: [
      'Small irregular water-soaked spots turning dark brown/black on leaves.',
      'Yellowing halos and premature leaf drop.',
    ],
    prevention: [
      'Use certified disease-free seed and resistant varieties.',
      'Rotate crops 2–3 years and use drip irrigation with mulch.',
    ],
    treatment: [
      'Remove severely affected leaves/plants early and avoid working in wet foliage.',
      'Consult local extension guidance for approved preventive management.',
    ],
  },
  makeHealthyEntry('pepper_bell__healthy', 'Pepper (Bell)'),
  {
    id: 'potato__early_blight',
    canonicalClass: 'potato__early_blight',
    plant: 'Potato',
    disease: 'Early Blight',
    isHealthy: false,
    category: 'Fungal (Alternaria solani)',
    image: null,
    summary: 'Fungal foliar disease (Alternaria solani) forming concentric target-like spots on older leaves.',
    symptoms: [
      "Dark brown circular spots with concentric rings ('bull's-eye' pattern).",
      'Yellowing around lesions starting on lower foliage.',
    ],
    prevention: [
      'Rotate away from solanaceous crops for 3 years.',
      'Use certified seed tubers, steady watering, and balanced fertility.',
    ],
    treatment: [
      'Remove severely blighted lower foliage on small plots.',
      'Consult local agricultural extension guidance for protective disease management.',
    ],
  },
  makeHealthyEntry('potato__healthy', 'Potato'),
  {
    id: 'potato__late_blight',
    canonicalClass: 'potato__late_blight',
    plant: 'Potato',
    disease: 'Late Blight',
    isHealthy: false,
    category: 'Oomycete (Phytophthora infestans)',
    image: '/assets/images/potato_late_blight.png',
    summary: 'Fast-spreading oomycete disease (Phytophthora infestans) thriving in cool, wet weather.',
    symptoms: [
      'Large irregular water-soaked dark blotches on leaf tips and margins.',
      'White fuzzy sporulation on leaf undersides under high humidity.',
    ],
    prevention: [
      'Plant certified blight-free seed tubers and destroy volunteer potatoes/cull piles.',
      'Hill soil over tubers and monitor regional blight alerts.',
    ],
    treatment: [
      'Immediately isolate and dispose of confirmed infected plants in bags (do not compost).',
      'Seek urgent local agricultural extension guidance.',
    ],
  },
  makeHealthyEntry('raspberry__healthy', 'Raspberry'),
  makeHealthyEntry('soybean__healthy', 'Soybean'),
  {
    id: 'squash__powdery_mildew',
    canonicalClass: 'squash__powdery_mildew',
    plant: 'Squash',
    disease: 'Powdery Mildew',
    isHealthy: false,
    category: 'Fungal (Cucurbit Mildew)',
    image: null,
    summary: 'Common cucurbit fungal disease producing talcum-like white coatings on older leaves.',
    symptoms: [
      'White powdery patches expanding across upper and lower leaf surfaces.',
      'Yellowing, drying, and collapse of heavily coated leaves.',
    ],
    prevention: [
      'Plant mildew-resistant squash varieties in full sun with generous spacing.',
      'Clear crop residue after harvest.',
    ],
    treatment: [
      'Prune heavily affected senescing leaves and consult local gardening/extension guidance for approved preventive controls.',
    ],
  },
  makeHealthyEntry('strawberry__healthy', 'Strawberry'),
  {
    id: 'strawberry__leaf_scorch',
    canonicalClass: 'strawberry__leaf_scorch',
    plant: 'Strawberry',
    disease: 'Leaf Scorch',
    isHealthy: false,
    category: 'Fungal (Diplocarpon earlianum)',
    image: null,
    summary: 'Fungal disease (Diplocarpon earlianum) causing coalescing purplish blotches and scorched foliage.',
    symptoms: [
      'Irregular dark purple-to-reddish blotches on upper leaf surfaces.',
      'Leaves dry, curl upward, and appear scorched in severe cases.',
    ],
    prevention: [
      'Plant resistant cultivars, use drip irrigation with straw mulch, and renovate beds after harvest.',
    ],
    treatment: [
      'Remove heavily scorched foliage and consult local berry extension guides for seasonal management.',
    ],
  },
  {
    id: 'tomato__bacterial_spot',
    canonicalClass: 'tomato__bacterial_spot',
    plant: 'Tomato',
    disease: 'Bacterial Spot',
    isHealthy: false,
    category: 'Bacterial (Xanthomonas spp.)',
    image: null,
    summary: 'Bacterial leaf and fruit disease caused by Xanthomonas spp. spread via splash and handling.',
    symptoms: [
      'Small dark water-soaked circular/angular spots on leaves.',
      'Yellowing around clustered spots and lower defoliation.',
    ],
    prevention: [
      'Use certified disease-free seed, mulch soil, water at base, and rotate crops 2–3 years.',
      'Avoid touching wet plants.',
    ],
    treatment: [
      'Prune and discard heavily affected lower leaves away from beds.',
      'Consult local agricultural extension guidance for integrated control.',
    ],
  },
  {
    id: 'tomato__early_blight',
    canonicalClass: 'tomato__early_blight',
    plant: 'Tomato',
    disease: 'Early Blight',
    isHealthy: false,
    category: 'Fungal (Alternaria solani)',
    image: '/assets/images/tomato_early_blight.png',
    summary: 'Common fungal disease caused by Alternaria solani beginning on older lower tomato leaves.',
    symptoms: [
      'Brown-to-black circular spots showing concentric target rings.',
      'Yellowing around infected areas and progressive lower leaf loss.',
    ],
    prevention: [
      'Stake/prune lower leaves near soil, apply mulch, avoid overhead watering, and rotate beds.',
    ],
    treatment: [
      'Remove severely infected lower leaves promptly and improve air circulation.',
      'Consult local agricultural guidance for approved protective options.',
    ],
  },
  makeHealthyEntry('tomato__healthy', 'Tomato', '/assets/images/healthy_leaf.png'),
  {
    id: 'tomato__late_blight',
    canonicalClass: 'tomato__late_blight',
    plant: 'Tomato',
    disease: 'Late Blight',
    isHealthy: false,
    category: 'Oomycete (Phytophthora infestans)',
    image: null,
    summary: 'Aggressive oomycete disease (Phytophthora infestans) capable of rapid foliage and fruit collapse.',
    symptoms: [
      'Large irregular water-soaked greenish-black leaf blotches and stem lesions.',
      'Fuzzy white sporulation on damp leaf undersides.',
    ],
    prevention: [
      'Choose resistant cultivars, eliminate nearby volunteer potatoes/tomatoes, and keep foliage dry.',
    ],
    treatment: [
      'Bag and remove confirmed infected plants immediately to limit airborne spread; contact local extension services.',
    ],
  },
  {
    id: 'tomato__leaf_mold',
    canonicalClass: 'tomato__leaf_mold',
    plant: 'Tomato',
    disease: 'Leaf Mold',
    isHealthy: false,
    category: 'Fungal (Passalora fulva)',
    image: null,
    summary: 'Fungal disease (Passalora fulva) prevalent in humid greenhouses and dense plantings.',
    symptoms: [
      'Pale green to yellow patches on upper leaf surfaces.',
      'Olive-green to purplish velvety mold directly beneath patches on leaf undersides.',
    ],
    prevention: [
      'Improve greenhouse ventilation to keep humidity below 85%.',
      'Water at soil level and select resistant varieties.',
    ],
    treatment: [
      'Carefully remove affected lower leaves and sanitize structures between seasons; consult extension guidance.',
    ],
  },
  {
    id: 'tomato__septoria_leaf_spot',
    canonicalClass: 'tomato__septoria_leaf_spot',
    plant: 'Tomato',
    disease: 'Septoria Leaf Spot',
    isHealthy: false,
    category: 'Fungal (Septoria lycopersici)',
    image: null,
    summary: 'Fungal foliage disease (Septoria lycopersici) causing abundant small circular gray-centered spots.',
    symptoms: [
      'Numerous tiny circular spots with dark borders and pale gray/tan centers.',
      'Rapid yellowing and defoliation progressing upward from lower leaves.',
    ],
    prevention: [
      'Clear all tomato debris after harvest, disinfect stakes, apply mulch, and avoid overhead irrigation.',
    ],
    treatment: [
      'Prune affected lower leaves early and consult local extension recommendations for preventive care.',
    ],
  },
  {
    id: 'tomato__spider_mites_two_spotted',
    canonicalClass: 'tomato__spider_mites_two_spotted',
    plant: 'Tomato',
    disease: 'Spider Mites (Two-Spotted Spider Mite)',
    isHealthy: false,
    category: 'Arthropod Pest (Tetranychus urticae)',
    image: null,
    summary: 'Sap-feeding arthropod pest (Tetranychus urticae) thriving in hot, dry, dusty conditions.',
    symptoms: [
      'Fine yellow/white pinpoint stippling across upper leaf surfaces.',
      'Bronzed brittle leaves and fine webbing underneath foliage.',
    ],
    prevention: [
      'Avoid drought stress, minimize surrounding dust, and conserve beneficial predatory insects.',
    ],
    treatment: [
      'Inspect leaf undersides closely and consult local integrated pest management (IPM) extension guidance.',
    ],
  },
  {
    id: 'tomato__target_spot',
    canonicalClass: 'tomato__target_spot',
    plant: 'Tomato',
    disease: 'Target Spot',
    isHealthy: false,
    category: 'Fungal (Corynespora cassiicola)',
    image: null,
    summary: 'Fungal disease (Corynespora cassiicola) producing sunken concentric brown lesions.',
    symptoms: [
      'Pinpoint spots expanding into sunken brown circular lesions with concentric rings and yellow halos.',
      'Progressive lower-canopy defoliation.',
    ],
    prevention: [
      'Maximize airflow via staking/spacing, use drip irrigation + mulch, and rotate crops.',
    ],
    treatment: [
      'Remove heavily affected lower leaves and consult local extension guidance for management schedules.',
    ],
  },
  {
    id: 'tomato__tomato_mosaic_virus',
    canonicalClass: 'tomato__tomato_mosaic_virus',
    plant: 'Tomato',
    disease: 'Tomato Mosaic Virus',
    isHealthy: false,
    category: 'Viral (Tobamovirus)',
    image: null,
    summary: 'Mechanically transmitted tobamovirus spread easily via hands, tools, and plant contact.',
    symptoms: [
      'Light-and-dark green mosaic mottling across leaflets.',
      'Narrowed, twisted, or blistered young foliage.',
    ],
    prevention: [
      'Use resistant cultivars and certified seed; wash hands and disinfect tools thoroughly before handling.',
    ],
    treatment: [
      'No antiviral cure exists; carefully bag and remove symptomatic plants without brushing healthy foliage and follow extension sanitation protocols.',
    ],
  },
  {
    id: 'tomato__tomato_yellow_leaf_curl_virus',
    canonicalClass: 'tomato__tomato_yellow_leaf_curl_virus',
    plant: 'Tomato',
    disease: 'Tomato Yellow Leaf Curl Virus',
    isHealthy: false,
    category: 'Viral (Begomovirus)',
    image: null,
    summary: 'Whitefly-vectored begomovirus causing severe leaf curling, yellowing, and stunting.',
    symptoms: [
      'Strong upward cupping/curling of young leaves with yellow margins.',
      'Stunted bushy growth and heavy blossom drop.',
    ],
    prevention: [
      'Grow TYLCV-resistant varieties, use insect-exclusion mesh in nurseries, and monitor whitefly vectors.',
    ],
    treatment: [
      'No chemical cure exists for viral infection; promptly rogue confirmed infected plants and consult local extension IPM guidance for whitefly management.',
    ],
  },
];

export const SUPPORTED_SPECIES = Array.from(
  new Set(DISEASE_CATALOG.map((item) => item.plant))
);

/**
 * Exact lookup by canonical class key. Never fabricates a fallback disease.
 */
export function lookupDiseaseByClass(canonicalClass) {
  if (!canonicalClass || typeof canonicalClass !== 'string') return null;
  const key = canonicalClass.trim().toLowerCase();
  return DISEASE_CATALOG.find((item) => item.id === key) || null;
}

/**
 * Verified model, dataset, and evaluation facts sourced directly from
 * `ml/configs/model_config.yaml`, `ml/configs/dataset_config.yaml`,
 * `backend/app/core/config.py`, and `ml/reports/phase5_research_report.md`.
 */
export const MODEL_TRANSPARENCY_SPECS = {
  architecture: 'AgriVision-CNN',
  checkpointVersion: 'exp_a_agrivision_cnn (Epoch 26)',
  totalParameters: '2,871,350',
  modelSizeFp32: '11.04 MB',
  numClasses: 38,
  numSpecies: SUPPORTED_SPECIES.length,
  inputResolution: '224 × 224 px RGB (aspect-ratio-preserving letterbox + ImageNet normalization)',
  supportedFormats: ['JPG', 'JPEG', 'PNG', 'WEBP'],
  maxUploadSize: '10 MB',
  minDimension: '32 × 32 px',
  datasets: {
    plantVillage: {
      name: 'PlantVillage (Primary Training, Validation & Internal Test)',
      trainCount: '37,844',
      valCount: '8,127',
      testCount: '8,123',
      classes: 38,
      notes: 'Controlled laboratory photographs of detached leaves on uniform backgrounds.',
    },
    plantDoc: {
      name: 'PlantDoc (External Real-World Evaluation Only)',
      totalCount: '2,554',
      mappedClasses: 28,
      overlapWithTrain: 0,
      notes: 'Uncontrolled field photographs with varied lighting, backgrounds, and multiple leaves.',
    },
  },
  metrics: {
    inDomainTest: {
      accuracy: '99.53%',
      top3Accuracy: '99.95%',
      macroF1: '99.39%',
      macroPrecision: '99.45%',
      macroRecall: '99.34%',
      mcc: '0.9951',
      rocAucMacro: '99.98%',
      calibrationTemp: '1.5622',
      eceAfterCalibration: '0.0021',
      brierAfterCalibration: '0.0068',
    },
    externalFieldPlantDoc: {
      accuracy: '9.24%',
      macroF1: '7.47%',
      accuracyDrop: '+90.29%',
      macroF1Drop: '+91.93%',
    },
    hardwareLatency: {
      cpuMs: '10.78 ms',
      gpuFp32Ms: '2.58 ms',
    },
  },
  uncertaintyThresholds: {
    minConfidence: '0.60 (60.0%)',
    maxEntropy: '1.60',
    minTop2Margin: '0.10',
    minPeakLogit: '2.00',
    maxEnergy: '-2.00',
  },
};
