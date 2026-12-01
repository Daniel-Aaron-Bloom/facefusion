'use strict';
// What the server build supports; index.html embeds the real values.
const RUNTIME = window.RUNTIME || { execution_providers: ['cpu'], device_providers: [], download_providers: ['github', 'huggingface'] };
/* Every interaction updates the DOM synchronously from local state.
   The server is told afterwards (fire-and-forget); nothing here awaits it. */

// crypto.randomUUID only exists in secure contexts (https/localhost); getRandomValues works everywhere.
const uuid = () => {
  if (typeof crypto.randomUUID === 'function') return crypto.randomUUID();
  const b = crypto.getRandomValues(new Uint8Array(16));
  b[6] = (b[6] & 0x0f) | 0x40; // version 4
  b[8] = (b[8] & 0x3f) | 0x80; // RFC 4122 variant
  const h = Array.from(b, x => x.toString(16).padStart(2, '0')).join('');
  return `${h.slice(0, 8)}-${h.slice(8, 12)}-${h.slice(12, 16)}-${h.slice(16, 20)}-${h.slice(20)}`;
};

const DEFAULTS = {
  processors: ['face_swapper'],
  face_detector_model: 'yolo_face', face_detector_size: '640x640', face_detector_score: 0.5, face_detector_margin: [0, 0, 0, 0], face_detector_angles: [0],
  face_landmarker_model: '2dfan4', face_landmarker_score: 0.5,
  face_tracker_score: 0, target_frame_amount: 2,
  face_selector_mode: 'reference', face_selector_order: 'large-small', reference_face_position: 0, reference_face_distance: 0.3,
  face_occluder_model: 'xseg_1', face_parser_model: 'bisenet_resnet_34',
  face_mask_types: ['box'], face_mask_areas: ['upper-face', 'lower-face', 'mouth'],
  face_mask_regions: ['skin', 'left-eyebrow', 'right-eyebrow', 'left-eye', 'right-eye', 'glasses', 'nose', 'mouth', 'upper-lip', 'lower-lip'],
  face_mask_blur: 0.3, face_mask_padding: [0, 0, 0, 0],
  face_swapper_model: 'hyperswap_1a_256', face_swapper_pixel_boost: '256x256', face_swapper_weight: 0.5,
  face_selector_gender: null, face_selector_race: null, face_selector_age_start: null, face_selector_age_end: null,
  age_modifier_model: 'fran', age_modifier_direction: 0,
  background_remover_model: 'modnet', background_remover_fill_color: [0, 0, 0, 0], background_remover_despill_color: [0, 0, 0, 0],
  deep_swapper_model: 'iperov/elon_musk_224', deep_swapper_morph: 100,
  expression_restorer_model: 'live_portrait', expression_restorer_factor: 80, expression_restorer_areas: ['upper-face', 'lower-face'],
  face_debugger_items: ['face-landmark-5/68', 'face-mask'],
  face_editor_model: 'live_portrait', face_editor_eyebrow_direction: 0, face_editor_eye_gaze_horizontal: 0, face_editor_eye_gaze_vertical: 0,
  face_editor_eye_open_ratio: 0, face_editor_lip_open_ratio: 0, face_editor_mouth_grim: 0, face_editor_mouth_pout: 0, face_editor_mouth_purse: 0,
  face_editor_mouth_smile: 0, face_editor_mouth_position_horizontal: 0, face_editor_mouth_position_vertical: 0,
  face_editor_head_pitch: 0, face_editor_head_yaw: 0, face_editor_head_roll: 0,
  face_enhancer_model: 'gfpgan_1.4', face_enhancer_blend: 80, face_enhancer_weight: 0.5,
  frame_colorizer_model: 'ddcolor', frame_colorizer_size: '256x256', frame_colorizer_blend: 100,
  frame_enhancer_model: 'span_kendata_x4', frame_enhancer_blend: 80,
  lip_syncer_model: 'wav2lip_gan_96', lip_syncer_weight: 0.5, voice_extractor_model: 'kim_vocal_2',
  output_image_quality: 80, output_image_scale: 1,
  trim_frame_start: null, trim_frame_end: null, reference_frame_number: 0,
  output_video_encoder: 'libx264', output_video_preset: 'veryfast', output_video_quality: 80, output_video_scale: 1, output_video_fps: null,
  output_audio_encoder: 'aac', output_audio_quality: 80, output_audio_volume: 100, execution_thread_count: 4,
  execution_providers: RUNTIME.execution_providers.slice(0, 1), execution_device_id: 0, download_providers: RUNTIME.download_providers.slice(), video_memory_strategy: 'tolerant',
};
const VIDEO_EXT = ['avi', 'm4v', 'mkv', 'mov', 'mp4', 'mpeg', 'mxf', 'webm', 'wmv'];
const AUDIO_EXT = ['flac', 'm4a', 'mp3', 'ogg', 'opus', 'wav'];
const isAudioName = n => AUDIO_EXT.includes((n.split('.').pop() || '').toLowerCase());
const isVideoName = n => VIDEO_EXT.includes((n.split('.').pop() || '').toLowerCase());

// processors that run on detected faces vs. on the whole frame (lip_syncer needs video + audio: not available yet)
const PROCESSORS = ['age_modifier', 'background_remover', 'deep_swapper', 'expression_restorer', 'face_debugger', 'face_editor', 'face_enhancer', 'face_swapper', 'frame_colorizer', 'frame_enhancer', 'lip_syncer'];

const SWAPPERS = {
  alphaface_256: ['256x256', '512x512', '768x768', '1024x1024'],
  blendswap_256: ['256x256', '384x384', '512x512', '768x768', '1024x1024'],
  ghost_1_256: ['256x256', '512x512', '768x768', '1024x1024'], ghost_2_256: ['256x256', '512x512', '768x768', '1024x1024'], ghost_3_256: ['256x256', '512x512', '768x768', '1024x1024'],
  hififace_unofficial_256: ['256x256', '512x512', '768x768', '1024x1024'],
  hyperswap_1a_256: ['256x256', '512x512', '768x768', '1024x1024'], hyperswap_1b_256: ['256x256', '512x512', '768x768', '1024x1024'], hyperswap_1c_256: ['256x256', '512x512', '768x768', '1024x1024'],
  inswapper_128: ['128x128', '256x256', '384x384', '512x512', '768x768', '1024x1024'], inswapper_128_fp16: ['128x128', '256x256', '384x384', '512x512', '768x768', '1024x1024'],
  simswap_256: ['256x256', '512x512', '768x768', '1024x1024'], simswap_unofficial_512: ['512x512', '768x768', '1024x1024'],
  uniface_256: ['256x256', '512x512', '768x768', '1024x1024'],
};
const DETECTORS = { many: ['640x640'], retinaface: ['160x160', '320x320', '480x480', '512x512', '640x640'], scrfd: ['160x160', '320x320', '480x480', '512x512', '640x640'], yolo_face: ['640x640'], yunet: ['640x640'] };
const AREAS = ['upper-face', 'lower-face', 'mouth'];
const REGIONS = ['skin', 'left-eyebrow', 'right-eyebrow', 'left-eye', 'right-eye', 'glasses', 'nose', 'mouth', 'upper-lip', 'lower-lip'];
const has = (k, v) => s => s[k].includes(v);
const uses = p => s => s.processors.includes(p);
const pad = (a, b) => Array.from({ length: Math.round((b - a) / 0.05) + 1 }, (_, i) => a + i * 0.05);

const slider = (k, label, min, max, step, extra = {}) => ({ k, type: 'range', min, max, step, label, ...extra });
const modelSelect = (k, module, extra = {}) => ({ k, type: 'select', options: () => MODELS[module], label: 'Model', ...extra });
const EDIT = (k, label) => slider('face_editor_' + k, label, -1, 1, 0.05);

const SECTIONS = [
  { title: 'Processors', open: true, fields: [
    { k: 'processors', type: 'chips-ordered', options: PROCESSORS, label: 'Applied in the order you pick them' },
  ]},
  { title: 'Face swapper', open: true, show: uses('face_swapper'), fields: [
    { k: 'face_swapper_model', type: 'select', options: () => Object.keys(SWAPPERS), label: 'Model' },
    { k: 'face_swapper_pixel_boost', type: 'select', options: s => SWAPPERS[s.face_swapper_model], label: 'Pixel boost' },
    slider('face_swapper_weight', 'Weight', 0, 1, 0.05),
  ]},
  { title: 'Deep swapper', open: true, show: uses('deep_swapper'), fields: [
    modelSelect('deep_swapper_model', 'deep_swapper'),
    slider('deep_swapper_morph', 'Morph', 0, 100, 1),
  ]},
  { title: 'Face enhancer', open: true, show: uses('face_enhancer'), fields: [
    modelSelect('face_enhancer_model', 'face_enhancer'),
    slider('face_enhancer_blend', 'Blend', 0, 100, 1),
    slider('face_enhancer_weight', 'Weight', 0, 1, 0.05, { show: s => s.face_enhancer_model === 'codeformer' }),
  ]},
  { title: 'Age modifier', open: true, show: uses('age_modifier'), fields: [
    { k: 'age_modifier_model', type: 'select', options: () => MODELS.age_modifier, label: 'Model' },
    slider('age_modifier_direction', 'Direction', -100, 100, 1),
  ]},
  { title: 'Expression restorer', open: true, show: uses('expression_restorer'), fields: [
    modelSelect('expression_restorer_model', 'expression_restorer'),
    slider('expression_restorer_factor', 'Factor', 0, 100, 1),
    { k: 'expression_restorer_areas', type: 'chips', options: ['upper-face', 'lower-face'], label: 'Areas' },
  ]},
  { title: 'Face editor', open: true, show: uses('face_editor'), fields: [
    modelSelect('face_editor_model', 'face_editor'),
    EDIT('eyebrow_direction', 'Eyebrow direction'), EDIT('eye_gaze_horizontal', 'Eye gaze horizontal'), EDIT('eye_gaze_vertical', 'Eye gaze vertical'),
    EDIT('eye_open_ratio', 'Eye open ratio'), EDIT('lip_open_ratio', 'Lip open ratio'),
    EDIT('mouth_grim', 'Mouth grim'), EDIT('mouth_pout', 'Mouth pout'), EDIT('mouth_purse', 'Mouth purse'), EDIT('mouth_smile', 'Mouth smile'),
    EDIT('mouth_position_horizontal', 'Mouth position horizontal'), EDIT('mouth_position_vertical', 'Mouth position vertical'),
    EDIT('head_pitch', 'Head pitch'), EDIT('head_yaw', 'Head yaw'), EDIT('head_roll', 'Head roll'),
  ]},
  { title: 'Face debugger', open: true, show: uses('face_debugger'), fields: [
    { k: 'face_debugger_items', type: 'chips', options: ['bounding-box', 'face-landmark-5', 'face-landmark-5/68', 'face-landmark-68', 'face-landmark-68/5', 'face-mask'], label: 'Items' },
  ]},
  { title: 'Lip syncer', open: true, show: uses('lip_syncer'), fields: [
    modelSelect('lip_syncer_model', 'lip_syncer'),
    slider('lip_syncer_weight', 'Weight', 0, 1, 0.05),
    { k: 'voice_extractor_model', type: 'select', options: () => ['kim_vocal_1', 'kim_vocal_2', 'uvr_mdxnet'], label: 'Voice extractor' },
  ]},
  { title: 'Frame enhancer', open: true, show: uses('frame_enhancer'), fields: [
    modelSelect('frame_enhancer_model', 'frame_enhancer'),
    slider('frame_enhancer_blend', 'Blend', 0, 100, 1),
  ]},
  { title: 'Frame colorizer', open: true, show: uses('frame_colorizer'), fields: [
    modelSelect('frame_colorizer_model', 'frame_colorizer'),
    { k: 'frame_colorizer_size', type: 'select', options: () => ['192x192', '256x256', '384x384', '512x512'], label: 'Size' },
    slider('frame_colorizer_blend', 'Blend', 0, 100, 1),
  ]},
  { title: 'Background remover', open: true, show: uses('background_remover'), fields: [
    modelSelect('background_remover_model', 'background_remover'),
    { k: 'background_remover_fill_color', type: 'ints4', max: 255, label: 'Fill colour (R, G, B, A)' },
    { k: 'background_remover_despill_color', type: 'ints4', max: 255, label: 'Despill colour (R, G, B, A)' },
  ]},
  { title: 'Face detector', show: s => s.processors.some(p => p !== 'background_remover' && p !== 'frame_enhancer' && p !== 'frame_colorizer'), fields: [
    { k: 'face_detector_model', type: 'select', options: () => Object.keys(DETECTORS), label: 'Model' },
    { k: 'face_detector_size', type: 'select', options: s => DETECTORS[s.face_detector_model], label: 'Size' },
    slider('face_detector_score', 'Score', 0, 1, 0.05),
    { k: 'face_detector_angles', type: 'chips', options: [0, 90, 180, 270], label: 'Angles (also try the frame rotated)' },
    { k: 'face_detector_margin', type: 'ints4', max: 100, label: 'Margin (top, right, bottom, left)' },
  ]},
  { title: 'Face landmarker', show: s => s.processors.some(p => !['background_remover', 'frame_enhancer', 'frame_colorizer'].includes(p)), fields: [
    { k: 'face_landmarker_model', type: 'select', options: () => ['many', '2dfan4', 'hrffa', 'peppa_wutz'], label: 'Model' },
    slider('face_landmarker_score', 'Score', 0, 1, 0.05),
  ]},
  { title: 'Face tracker', show: s => !!state.target?.isVideo && s.processors.some(p => !['background_remover', 'frame_enhancer', 'frame_colorizer'].includes(p)), fields: [
    slider('face_tracker_score', 'Overlap needed to follow a face (0 = off)', 0, 0.5, 0.05),
    slider('target_frame_amount', 'Neighbouring frames each side', 0, 10, 1, { show: s => s.face_tracker_score > 0 }),
  ]},
  { title: 'Face selector', show: s => s.processors.some(p => !['background_remover', 'frame_enhancer', 'frame_colorizer'].includes(p)), fields: [
    { k: 'face_selector_mode', type: 'select', options: () => ['many', 'one', 'reference'], label: 'Mode' },
    { k: 'face_selector_order', type: 'select', options: () => ['left-right', 'right-left', 'top-bottom', 'bottom-top', 'small-large', 'large-small', 'best-worst', 'worst-best'], label: 'Order', show: s => s.face_selector_mode !== 'reference' },
    slider('reference_face_position', 'Reference face position', 0, 20, 1, { show: s => s.face_selector_mode === 'reference' }),
    slider('reference_face_distance', 'Reference distance', 0, 1, 0.05, { show: s => s.face_selector_mode === 'reference' }),
    { k: 'face_selector_gender', type: 'select', nullable: true, options: () => ['auto', 'female', 'male'], label: 'Gender' },
    { k: 'face_selector_race', type: 'select', nullable: true, options: () => ['auto', 'white', 'black', 'latino', 'asian', 'indian', 'arabic'], label: 'Race' },
    slider('face_selector_age_start', 'Age start', 0, 100, 1),
    slider('face_selector_age_end', 'Age end', 0, 100, 1),
  ]},
  { title: 'Face masker', show: s => s.processors.some(p => !['background_remover', 'frame_enhancer', 'frame_colorizer'].includes(p)), fields: [
    { k: 'face_mask_types', type: 'chips', options: ['box', 'occlusion', 'area', 'region'], label: 'Mask types' },
    slider('face_mask_blur', 'Blur', 0, 1, 0.05, { show: has('face_mask_types', 'box') }),
    { k: 'face_mask_padding', type: 'ints4', max: 100, label: 'Padding (top, right, bottom, left)', show: has('face_mask_types', 'box') },
    { k: 'face_occluder_model', type: 'select', options: () => ['xseg_1', 'xseg_2', 'xseg_3'], label: 'Occluder model', show: has('face_mask_types', 'occlusion') },
    { k: 'face_mask_areas', type: 'chips', options: AREAS, label: 'Areas', show: has('face_mask_types', 'area') },
    { k: 'face_parser_model', type: 'select', options: () => ['bisenet_resnet_18', 'bisenet_resnet_34'], label: 'Parser model', show: has('face_mask_types', 'region') },
    { k: 'face_mask_regions', type: 'chips', options: REGIONS, label: 'Regions', show: has('face_mask_types', 'region') },
  ]},
  { title: 'Video output', open: true, show: () => !!state.target?.video, fields: [
    { k: 'output_video_encoder', type: 'select', options: () => ['libx264', 'libx265', 'libvpx-vp9', 'h264_videotoolbox', 'hevc_videotoolbox', 'h264_nvenc', 'hevc_nvenc', 'h264_amf', 'hevc_amf', 'h264_qsv', 'hevc_qsv'], label: 'Video encoder' },
    { k: 'output_video_preset', type: 'select', options: () => ['ultrafast', 'superfast', 'veryfast', 'faster', 'fast', 'medium', 'slow', 'slower', 'veryslow'], label: 'Preset' },
    slider('output_video_quality', 'Video quality', 0, 100, 1),
    slider('output_video_scale', 'Video scale', 0.25, 8, 0.25),
    slider('output_video_fps', 'Output fps (double-click = source)', 1, 120, 1),
    { k: 'output_audio_encoder', type: 'select', options: () => ['aac', 'libmp3lame', 'libopus', 'libvorbis', 'flac', 'pcm_s16le', 'pcm_s32le'], label: 'Audio encoder' },
    slider('output_audio_quality', 'Audio quality', 0, 100, 1),
    slider('output_audio_volume', 'Audio volume (0 = no audio)', 0, 100, 1),
  ]},
  { title: 'Output', fields: [
    slider('output_image_quality', 'Image quality', 0, 100, 1),
    slider('output_image_scale', 'Image scale', 0.25, 8, 0.25),
  ]},
  { title: 'Execution', fields: [
    { k: 'execution_providers', type: 'chips', options: RUNTIME.execution_providers, label: 'Execution providers (the first that can run a model is used)' },
    slider('execution_device_id', 'Device (GPU number)', 0, 7, 1, { show: s => s.execution_providers.some(p => RUNTIME.device_providers.includes(p)) }),
    slider('execution_thread_count', 'Parallel frames', 1, 16, 1),
    { k: 'video_memory_strategy', type: 'select', options: () => ['tolerant', 'moderate', 'strict'], label: 'Video memory strategy (moderate / strict free models after a job)' },
    { k: 'download_providers', type: 'chips', options: RUNTIME.download_providers, label: 'Download providers' },
  ]},
];

const $ = (sel, root = document) => root.querySelector(sel);
const el = (tag, props = {}, ...kids) => { const n = Object.assign(document.createElement(tag), props); n.append(...kids); return n; };
const resetButton = (title, onclick, className = 'reset') => el('button', { type: 'button', className, title, ariaLabel: title, textContent: className === 'reset' ? '↺' : 'Reset', onclick });
/** A reset button after a standalone slider (not part of the settings); it greys out while the slider sits at `initial`. */
function addSliderReset(input, initial) {
  const b = resetButton('Reset to default', () => { input.value = initial; input.dispatchEvent(new Event('input')); });
  const sync = () => { b.disabled = parseFloat(input.value) === initial; };
  input.addEventListener('input', sync);
  input.after(b); sync();
}

/* ---------- state ---------- */
const state = {
  settings: { ...DEFAULTS, ...JSON.parse(localStorage.getItem('ff.settings') || '{}') },
  sources: [], target: null,
  jobs: [], readiness: null, view: 'preview', activeOutput: null,
  live: localStorage.getItem('ff.live') !== '0',
  frame: 0,
  stored: { drafted: [], queued: [], completed: [], failed: [] }, selectedJob: localStorage.getItem('ff.job') || '', jobMessage: '', jobError: false,
  bench: { running: false, current: null, results: [], error: null }, benchRes: JSON.parse(localStorage.getItem('ff.benchRes') || '["240p","720p"]'),
  preview: null, previewBusy: '', previewError: '',   // preview: { url, tier, subject }
};
const refreshers = [];
/* webcam session (see the webcam section below) */
const CAM_RESOLUTIONS = ['320x240', '640x480', '800x600', '1024x768', '1280x720', '1280x960', '1920x1080'];
const CAM_MODES = { inline: 'In the browser', udp: 'UDP stream (udp://localhost:27000)', v4l2: 'Virtual camera (v4l2, Linux)' };
const cam = {
  active: false, ws: null, stream: null, ready: false, started: false, size: [640, 480],
  seq: 0, drawn: 0, inflight: 0, lastSend: 0, lastReply: 0, tick: 0, syncTimer: 0, retry: 0,
  sent: new Map(), limit: 1, minRtt: Infinity, limitAt: 0,
  busy: '', error: false, note: '', stats: [],
  opts: { device: '', resolution: '640x480', mode: 'inline', fps: 30, ...JSON.parse(localStorage.getItem('ff.cam') || '{}') },
};

/* ---------- settings: instant locally, synced in the background ---------- */
let syncTimer = 0;
const setSetting = (k, v) => setSettings({ [k]: v });
const isDefault = k => JSON.stringify(state.settings[k]) === JSON.stringify(DEFAULTS[k]);
const defaultsFor = keys => Object.fromEntries(keys.map(k => [k, structuredClone(DEFAULTS[k])]));
function setSettings(patch) {
  Object.assign(state.settings, patch);
  const swapper = SWAPPERS[state.settings.face_swapper_model];
  if (!swapper.includes(state.settings.face_swapper_pixel_boost)) state.settings.face_swapper_pixel_boost = swapper[0];
  const sizes = DETECTORS[state.settings.face_detector_model];
  if (!sizes.includes(state.settings.face_detector_size)) state.settings.face_detector_size = sizes[sizes.length - 1];
  localStorage.setItem('ff.settings', JSON.stringify(state.settings));
  refreshers.forEach(f => f());
  renderRun();
  renderFramebar();
  schedulePreview();
  camSync(); renderCam();
  clearTimeout(syncTimer);
  syncTimer = setTimeout(syncSettings, 120);
}
function syncSettings() {
  fetch('/api/settings', { method: 'PUT', headers: { 'content-type': 'application/json' }, body: JSON.stringify(state.settings) }).catch(() => {});
}

/* ---------- controls ---------- */
function buildControls() {
  const root = $('#controls');
  for (const section of SECTIONS) {
    const box = el('div', { className: 'fields' });
    const boxReset = resetButton('Reset this box to its initial values', e => { e.preventDefault(); e.stopPropagation(); setSettings(defaultsFor(section.fields.map(f => f.k))); }, 'reset box');
    const details = el('details', { open: !!section.open }, el('summary', {}, el('span', { className: 'title', textContent: section.title }), boxReset), box);
    root.append(details);
    refreshers.push(() => { boxReset.disabled = section.fields.every(f => isDefault(f.k)); });
    if (section.show) refreshers.push(() => { details.hidden = !section.show(state.settings); });
    for (const f of section.fields) {
      const wrap = el('div', { className: 'field' });
      const out = el('b');
      const head = el('div', { className: 'field-head' }, el('label', {}, el('span', {}, f.label), out));
      let reset = null;
      const id = 'f-' + f.k;
      let input, refresh;
      if (f.type === 'select') {
        input = el('select', { id });
        input.onchange = () => setSetting(f.k, f.nullable && input.value === '' ? null : input.value);
        refresh = s => {
          const opts = f.nullable ? ['', ...f.options(s)] : f.options(s);
          if (input.dataset.sig !== opts.join()) { input.replaceChildren(...opts.map(o => el('option', { value: o, textContent: o || '—' }))); input.dataset.sig = opts.join(); }
          input.value = s[f.k] ?? '';
        };
      } else if (f.type === 'range') {
        input = el('input', { id, type: 'range', min: f.min, max: f.max, step: f.step });
        reset = resetButton('Reset to default', () => setSetting(f.k, structuredClone(DEFAULTS[f.k])));
        input.oninput = () => setSetting(f.k, parseFloat(input.value));
        if (DEFAULTS[f.k] === null) { input.title = 'Double-click to turn off'; input.ondblclick = () => setSetting(f.k, null); }
        refresh = s => { input.value = s[f.k] ?? f.min; out.textContent = s[f.k] ?? 'off'; };
      } else if (f.type === 'chips' || f.type === 'chips-ordered') {
        input = el('div', { className: 'chips', role: 'group' });
        const chips = f.options.map(o => {
          const chip = el('span', { className: 'chip', tabIndex: 0, role: 'checkbox', textContent: o });
          const toggle = () => {
            const cur = state.settings[f.k], on = cur.includes(o);
            if (on && cur.length === 1) return;
            // 'chips-ordered' keeps the order of selection (processors run in that order); 'chips' keeps option order
            setSetting(f.k, on ? cur.filter(x => x !== o) : f.type === 'chips-ordered' ? [...cur, o] : f.options.filter(x => cur.includes(x) || x === o));
          };
          chip.onclick = toggle;
          chip.onkeydown = e => { if (e.key === ' ' || e.key === 'Enter') { e.preventDefault(); toggle(); } };
          return chip;
        });
        input.append(...chips);
        refresh = s => chips.forEach((c, i) => { const on = s[f.k].includes(f.options[i]); c.classList.toggle('on', on); c.setAttribute('aria-checked', on); });
      } else if (f.type === 'ints4') {
        input = el('div', { className: 'chips' });
        reset = resetButton('Reset to default', () => setSetting(f.k, structuredClone(DEFAULTS[f.k])));
        const boxes = [0, 1, 2, 3].map(i => {
          const r = el('input', { type: 'range', min: 0, max: f.max, step: 1, ariaLabel: String(i + 1) });
          r.oninput = () => { const p = [...state.settings[f.k]]; p[i] = parseInt(r.value, 10); setSetting(f.k, p); };
          return r;
        });
        input.style.display = 'grid'; input.style.gap = '4px'; input.append(...boxes);
        refresh = s => { boxes.forEach((r, i) => r.value = s[f.k][i]); out.textContent = s[f.k].join(' · '); };
      }
      if (reset) head.append(reset);
      wrap.append(head, input);
      box.append(wrap);
      refreshers.push(() => { wrap.hidden = f.show ? !f.show(state.settings) : false; refresh(state.settings); if (reset) reset.disabled = isDefault(f.k); });
    }
  }
  refreshers.forEach(f => f());
}

/* ---------- files: preview instantly, upload in the background ---------- */
function sourcesUsed() { const n = sourceNeeds(); return [...(n.image ? sourceImages() : []), ...(n.audio && sourceAudio() ? [sourceAudio()] : [])]; }
const sourceImages = () => state.sources.filter(s => !s.isAudio);
const sourceAudio = () => state.sources.find(s => s.isAudio);
/** What the current processors need from the sources. */
function sourceNeeds() {
  const p = state.settings.processors;
  return { image: p.includes('face_swapper'), audio: p.includes('lip_syncer') };
}
function sourcesReady() {
  const n = sourceNeeds();
  return (!n.image || sourceImages().length > 0) && (!n.audio || !!sourceAudio());
}
function addFile(kind, file) {
  const isVideo = file.type.startsWith('video/') || isVideoName(file.name);
  const isAudio = file.type.startsWith('audio/') || isAudioName(file.name);
  if (!(file.type.startsWith('image/') || (kind === 'target' && isVideo) || (kind === 'source' && isAudio))) return;
  const item = { id: uuid(), name: file.name, url: URL.createObjectURL(file), progress: 0, done: false, error: null, isVideo: kind === 'target' && isVideo, isAudio: kind === 'source' && isAudio, video: null };
  if (item.isAudio) state.sources = state.sources.filter(s => !s.isAudio);   // one audio track at a time
  if (kind === 'target') {
    if (state.target) URL.revokeObjectURL(state.target.url);
    state.target = item; state.view = 'preview'; state.userPickedTarget = false; state.preview = null; state.frame = 0;
    state.settings.trim_frame_start = state.settings.trim_frame_end = null; state.settings.reference_frame_number = 0;
  }
  else state.sources.push(item);
  render();
  schedulePreview(); camSync();
  const xhr = new XMLHttpRequest();
  xhr.open('PUT', `/api/uploads/${item.id}?name=${encodeURIComponent(file.name)}`);
  xhr.upload.onprogress = e => { item.progress = e.loaded / e.total; renderThumbs(); };
  xhr.onload = () => {
    item.done = xhr.status < 300; item.error = item.done ? null : (xhr.responseText || 'upload failed'); item.progress = 1;
    if (item.done && item.isVideo) { try { item.video = JSON.parse(xhr.responseText).video; } catch {} }
    renderThumbs();
    if (item.video) { refreshers.forEach(f => f()); renderFramebar(); if (state.target === item) schedulePreview(); }
  };
  xhr.onerror = () => { item.error = 'upload failed'; renderThumbs(); };
  xhr.send(file);
}
function removeSource(id) { state.sources = state.sources.filter(s => s.id !== id); render(); schedulePreview(); camSync(); }

function removeTarget() {
  if (!state.target) return;
  URL.revokeObjectURL(state.target.url);
  state.target = null; state.preview = null; state.frame = 0; state.view = 'target'; state.userPickedTarget = false;
  setSettings({ trim_frame_start: null, trim_frame_end: null, reference_frame_number: 0 });   // also refreshes the controls, cancels the preview and syncs
  render();
}

function renderThumbs() {
  const fill = (host, items, remove) => host.replaceChildren(...items.map(it => {
    const t = el('div', { className: 'thumb' + (it.done ? ' done' : ''), title: it.error || it.name }, it.isAudio ? el('div', { className: 'audio-tile', textContent: '♪ ' + it.name }) : it.isVideo ? el('video', { src: it.url + '#t=0.1', muted: true, preload: 'metadata' }) : el('img', { src: it.url, alt: it.name }), el('div', { className: 'up' }));
    $('.up', t).style.width = (it.progress * 100) + '%';
    const b = el('button', { textContent: '×', ariaLabel: 'Remove ' + it.name }); b.onclick = e => { e.stopPropagation(); remove(it); }; t.append(b);
    return t;
  }));
  fill($('#thumbs-source'), state.sources, it => removeSource(it.id));
  fill($('#thumbs-target'), state.target ? [state.target] : [], removeTarget);
}

function wireDrop(kind) {
  const drop = $('#drop-' + kind), input = $('#file-' + kind);
  const open = () => input.click();
  drop.onclick = open;
  drop.onkeydown = e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); open(); } };
  input.onchange = () => { [...input.files].forEach(f => addFile(kind, f)); input.value = ''; };
  drop.ondragover = e => { e.preventDefault(); drop.classList.add('over'); };
  drop.ondragleave = () => drop.classList.remove('over');
  drop.ondrop = e => { e.preventDefault(); drop.classList.remove('over'); const files = [...e.dataTransfer.files]; (kind === 'target' ? files.slice(0, 1) : files).forEach(f => addFile(kind, f)); };
}

/* ---------- stage ---------- */
function renderStage() {
  const out = state.activeOutput, pv = state.preview;
  let view = state.view;
  if (view === 'output' && !out) view = 'preview';
  if (view === 'preview' && !pv) view = 'target';
  if (view === 'webcam' && !cam.active) view = pv ? 'preview' : 'target';
  const camView = view === 'webcam';
  let kind = 'image', src;
  if (camView) src = null;
  else if (view === 'output') { src = `/api/outputs/${out}`; kind = isVideoName(out) ? 'video' : 'image'; }
  else if (view === 'preview') src = pv.url;
  else { src = state.target?.url; kind = state.target?.isVideo ? 'video' : 'image'; }
  const img = $('#stage-img'), vid = $('#stage-video');
  img.hidden = !(src && kind === 'image');
  vid.hidden = !(src && kind === 'video');
  $('#stage-empty').hidden = !!src || camView;
  $('#stage-cam').hidden = !camView;
  $('.live').hidden = camView;
  if (src && kind === 'image' && img.getAttribute('src') !== src) img.src = src;
  if (src && kind === 'video') {
    if (vid.getAttribute('src') !== src) vid.src = src;
  } else if (!vid.paused) vid.pause();
  vid.dataset.role = view;
  const tabs = $('#stage-tabs');
  tabs.hidden = !(pv || out || cam.active);
  tabs.querySelector('[data-view=webcam]').hidden = !cam.active;
  tabs.querySelector('[data-view=preview]').hidden = !pv;
  tabs.querySelector('[data-view=output]').hidden = !out;
  tabs.querySelectorAll('button').forEach(b => b.classList.toggle('on', b.dataset.view === view));
  renderBadge(view);
}
const TIER_LABEL = { fake: 'instant preview', fast: 'fast preview' };
function renderBadge(view = state.view) {
  const badge = $('#stage-badge');
  if (view === 'webcam' && cam.active) {
    const text = cam.error ? cam.note : cam.busy || camStats();
    badge.hidden = !text; badge.textContent = text; badge.className = 'stage-badge ' + (cam.error ? 'error' : cam.busy ? 'busy' : '');
    return;
  }
  const pv = state.preview;
  let text = '', cls = '';
  if (state.previewError) { text = state.previewError; cls = 'error'; }
  else if (state.previewBusy) { text = state.previewBusy; cls = 'busy'; }
  else if (view === 'preview' && pv && TIER_LABEL[pv.tier]) text = TIER_LABEL[pv.tier];
  badge.hidden = !text || !state.live;
  badge.textContent = text;
  badge.className = 'stage-badge ' + cls;
}
document.querySelectorAll('#stage-tabs button').forEach(b => b.onclick = () => { state.view = b.dataset.view; state.userPickedTarget = b.dataset.view === 'target'; renderStage(); });

/* ---------- video: scrubber, trim, reference frame ---------- */
const fmtTime = t => `${Math.floor(t / 60)}:${(t % 60).toFixed(2).padStart(5, '0')}`;
function renderFramebar() {
  const v = state.target?.video, bar = $('#framebar');
  bar.hidden = !v;
  if (!v) return;
  const slider = $('#frame-slider');
  slider.max = Math.max(0, v.frames - 1);
  slider.value = state.frame;
  $('#frame-label').textContent = `frame ${state.frame} / ${v.frames - 1} · ${fmtTime(state.frame / v.fps)} of ${fmtTime(v.duration)} · ${v.width}×${v.height} @ ${v.fps.toFixed(2)} fps`;
  const s = state.settings;
  $('#trim-label').textContent = `trim ${s.trim_frame_start ?? 0}–${s.trim_frame_end ?? v.frames} · reference frame ${s.reference_frame_number}`;
}
function setFrame(n, { seekVideo = true } = {}) {
  const v = state.target?.video;
  if (!v) return;
  state.frame = Math.max(0, Math.min(v.frames - 1, n));
  renderFramebar();
  const vid = $('#stage-video');
  if (seekVideo && vid.dataset.role === 'target') vid.currentTime = state.frame / v.fps;   // instant: local file, no server
  schedulePreview();
}
$('#frame-slider').oninput = e => setFrame(parseInt(e.target.value, 10));
$('#stage-video').addEventListener('seeked', e => {
  const v = state.target?.video;
  if (v && e.target.dataset.role === 'target') { const n = Math.round(e.target.currentTime * v.fps); if (n !== state.frame) setFrame(n, { seekVideo: false }); }
});
$('#trim-start').onclick = () => setSetting('trim_frame_start', state.frame);
$('#trim-end').onclick = () => setSetting('trim_frame_end', state.frame);
$('#ref-frame').onclick = () => setSetting('reference_frame_number', state.frame);
$('#trim-clear').onclick = () => { state.settings.trim_frame_start = state.settings.trim_frame_end = null; setSetting('trim_frame_end', null); };

/* ---------- live preview: progressive, cancellable, never blocks the UI ---------- */
let previewTimer = 0, previewCtl = null, previewSeq = 0;
const previewSubject = () => JSON.stringify([state.target?.id, state.frame, state.sources.map(s => s.id), state.settings.processors, state.settings.face_swapper_model, state.settings.deep_swapper_model]);

function cancelPreview() { clearTimeout(previewTimer); previewCtl?.abort(); previewCtl = null; ++previewSeq; state.previewBusy = ''; }
function schedulePreview() {
  clearTimeout(previewTimer);
  if (cam.active || !state.live || !state.target || (state.target.isVideo && !state.target.video && state.frame > 0) || !sourcesReady()) { cancelPreview(); state.previewError = ''; renderBadge(); return; }
  state.previewBusy = 'Refining…'; renderBadge();          // feedback is immediate; the request follows shortly
  previewTimer = setTimeout(startPreview, 90);
}
async function startPreview() {
  previewCtl?.abort();
  const ctl = previewCtl = new AbortController(), seq = ++previewSeq, subject = previewSubject();
  const body = JSON.stringify({ source_ids: sourcesUsed().map(s => s.id), target_id: state.target.id, frame: state.frame, settings: state.settings });
  state.previewError = '';
  try {
    const res = await fetch('/api/preview', { method: 'POST', headers: { 'content-type': 'application/json' }, body, signal: ctl.signal });
    const reader = res.body.getReader(), decoder = new TextDecoder();
    let buf = '';
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      let nl;
      while ((nl = buf.indexOf('\n')) >= 0) {
        const line = buf.slice(0, nl); buf = buf.slice(nl + 1);
        if (line && seq === previewSeq) onPreviewMessage(JSON.parse(line), subject);
      }
    }
  } catch (e) {
    if (e.name !== 'AbortError' && seq === previewSeq) { state.previewError = 'Preview unavailable'; }
  } finally {
    if (seq === previewSeq) { state.previewBusy = ''; renderStage(); }
  }
}
function onPreviewMessage(m, subject) {
  if (m.tier === 'status') { state.previewBusy = m.message === 'waiting for uploads' ? 'Uploading…' : m.message === 'loading models' || m.message === 'loading face models' ? 'Loading models…' : 'Refining…'; return renderBadge(); }
  if (m.tier === 'error') { state.previewError = m.message; return renderStage(); }
  if (m.tier === 'done') return;
  // Within the same subject only a finished preview replaces what is on screen: tweaking a slider must not
  // flash back to a rougher tier. When the subject changes (new face, new model) the first rough tier is a win.
  const same = state.preview && state.preview.subject === subject;
  if (same && m.tier !== 'full') return;
  state.preview = { url: m.image, tier: m.tier, subject };
  if (state.view === 'target' && !state.userPickedTarget) state.view = 'preview';
  state.previewBusy = m.tier === 'full' ? '' : 'Refining…';
  renderStage();
}
$('#live').checked = state.live;
$('#live').onchange = e => {
  state.live = e.target.checked; localStorage.setItem('ff.live', state.live ? '1' : '0');
  if (!state.live) { cancelPreview(); if (state.view === 'preview') state.view = 'target'; renderStage(); } else { state.view = 'preview'; schedulePreview(); }
};

/* ---------- run + queue ---------- */
function renderRun() {
  const needs = sourceNeeds();
  const ok = sourcesReady() && state.target;
  const ready = state.readiness?.ready;
  $('#run').disabled = !ok;
  $('#run').textContent = ready === false ? 'Queue run' : 'Run';
  $('#runhint').textContent = !ok ? (!state.target ? 'Pick a target' : needs.audio && !sourceAudio() ? 'Pick an audio source for the lip syncer' : 'Pick a source face')
    : ready === false ? 'Models are still loading — the run will start automatically when they are ready'
    : state.readiness ? 'Ready' : '';
}
$('#run').onclick = () => {
  const job = { id: uuid(), source_ids: sourcesUsed().map(s => s.id), target_id: state.target.id, settings: structuredClone(state.settings) };
  state.jobs.push({ id: job.id, status: 'queued', progress: 0, message: 'queued', output: null, error: null, name: state.target.name });
  renderQueue();
  fetch('/api/jobs', { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(job) }).catch(() => {
    const j = state.jobs.find(j => j.id === job.id); if (j) { j.status = 'failed'; j.error = 'could not reach server'; renderQueue(); }
  });
};

$('#queue-clear').onclick = () => {
  state.jobs = state.jobs.filter(j => ['queued', 'waiting_uploads', 'waiting_models', 'running'].includes(j.status)); renderQueue();
  fetch('/api/jobs/clear', { method: 'POST' }).catch(() => {});
};

const STATUS = { queued: 'Queued', waiting_uploads: 'Uploading files', waiting_models: 'Waiting for models', running: 'Processing', done: 'Done', failed: 'Failed', cancelled: 'Cancelled' };
function renderQueue() {
  const pct = n => Math.round(n * 100) + '%';
  const finished = state.jobs.filter(j => !['queued', 'waiting_uploads', 'waiting_models', 'running'].includes(j.status));
  $('#queue-clear').hidden = !finished.length;
  $('#queue').replaceChildren(...state.jobs.slice().reverse().map(j => {
    const waiting = j.status === 'waiting_models';
    const p = waiting ? (state.readiness?.progress ?? 0) : j.progress;
    const live = ['queued', 'waiting_uploads', 'waiting_models', 'running'].includes(j.status);
    const status = el('span', { className: 's', textContent: STATUS[j.status] + (waiting || j.status === 'running' ? ' · ' + pct(p) : '') });
    const right = el('span', {}, status);
    const title = el('span', { className: 't' }, ...(j.kind && j.kind !== 'run' ? [el('span', { className: 'kind', textContent: j.kind })] : []), el('span', { textContent: j.name || 'Job' }));
    const card = el('div', { className: 'job ' + j.status }, title, right);
    if (!live) {
      const dismiss = el('button', { className: 'dismiss', textContent: '×', title: 'Dismiss', 'aria-label': 'Dismiss' });
      dismiss.onclick = () => {
        state.jobs = state.jobs.filter(x => x !== j); renderQueue();
        fetch(`/api/jobs/${j.id}`, { method: 'DELETE' }).catch(() => {});
      };
      right.append(' ', dismiss);
    }
    if (live) {
      const cancel = el('button', { textContent: 'Cancel' });
      cancel.onclick = () => fetch(`/api/jobs/${j.id}/cancel`, { method: 'POST' });
      right.append(' ', cancel);
      const bar = el('div', { className: 'bar' + (waiting ? ' wait' : '') }, el('i'));
      $('i', bar).style.width = pct(p);
      card.append(bar);
    }
    if (j.status === 'running' && j.message && j.message !== 'processing') card.append(el('div', { className: 'msg', textContent: j.message }));
    if (j.output) {
      const view = el('a', { href: '#', textContent: 'View output' });
      view.onclick = e => { e.preventDefault(); state.activeOutput = j.output; state.view = 'output'; renderStage(); };
      card.append(view);
    }
    if (j.error) card.append(el('div', { className: 'err', textContent: j.error }));
    return card;
  }));
}

/* ---------- readiness meter ---------- */
function renderReadiness() {
  const r = state.readiness, btn = $('#readiness');
  if (!r) return;
  const total = r.required.length, ready = r.required.filter(u => u.phase === 'ready' || u.phase === 'released').length;
  btn.classList.toggle('ready', r.ready);
  btn.classList.toggle('failed', r.failed);
  $('#readiness-label').textContent = r.failed ? 'Model failed' : r.ready ? 'Server ready' : `Loading models ${ready}/${total}`;
  $('#meter-fill').style.width = Math.round(r.progress * 100) + '%';
  $('#readiness-pct').textContent = r.ready ? '' : Math.round(r.progress * 100) + '%';
  const detail = $('#readiness-detail');
  if (!detail.hidden) detail.replaceChildren(...r.required.map(u => {
    const mb = n => (n / 1048576).toFixed(0) + ' MB';
    const text = u.phase === 'downloading' ? (u.total ? `${mb(u.downloaded)} / ${mb(u.total)}` : 'starting…') : u.phase === 'loading' ? 'loading…' : u.phase === 'released' ? 'freed, loads when needed' : u.phase;
    const row = el('div', { className: 'unit' }, el('span', { className: 'name', textContent: u.label }), el('span', { className: 'state ' + u.phase, textContent: text }));
    if (u.phase !== 'ready' && u.phase !== 'released') { const bar = el('div', { className: 'bar' }, el('i')); $('i', bar).style.width = Math.round(u.progress * 100) + '%'; row.append(bar); }
    if (u.error) row.append(el('div', { className: 'err', textContent: u.error }));
    return row;
  }));
}
$('#readiness').onclick = () => {
  const d = $('#readiness-detail'); d.hidden = !d.hidden;
  $('#readiness').setAttribute('aria-expanded', String(!d.hidden));
  renderReadiness();
};


/* ---------- webcam: your camera is on screen instantly; processed frames take over when the models are ready ---------- */
/* The browser owns the camera. Frames go to the server over one WebSocket (JPEG up, JPEG down); the server drops
   frames it has no free worker for, so latency stays bounded. Settings changes are sent live and never stop the stream. */
const camSize = () => cam.opts.resolution.split('x').map(Number);
const camThreads = () => Math.max(1, state.settings.execution_thread_count | 0);
/** How many frames may be in flight. Parallel workers help only while they overlap; once frames queue behind a slow
    model the round trip grows without adding throughput, so back off until it is close to a single frame's time. */
function camAdapt(rtt) {
  const now = performance.now();
  cam.minRtt = Math.min(rtt, cam.minRtt * 1.01);
  if (now - cam.limitAt < 700) return;
  if (rtt > cam.minRtt * 2.2 && cam.limit > 1) { cam.limit--; cam.limitAt = now; }
  else if (rtt < cam.minRtt * 1.5 && cam.limit < camThreads()) { cam.limit++; cam.limitAt = now; }
}
const camMaxInflight = () => Math.min(camThreads(), Math.max(1, cam.limit));
function camStats() {
  const s = cam.stats; if (s.length < 2) return '';
  const span = (s[s.length - 1].t - s[0].t) / 1000, ms = s.reduce((a, x) => a + x.ms, 0) / s.length;
  return `${((s.length - 1) / Math.max(span, 1e-3)).toFixed(1)} fps · ${Math.round(ms)} ms`;
}
function camNote(text, error = false) {
  cam.note = text; cam.error = error;
  const el = $('#cam-status'); el.textContent = text; el.className = 'status-line' + (error ? ' error' : '');
  renderBadge();
}
function renderCam() {
  const on = cam.active;
  $('#cam-start').hidden = on; $('#cam-stop').hidden = !on;
  $('#cam-start').disabled = !sourcesReady();
  ['cam-device', 'cam-resolution', 'cam-mode'].forEach(id => { $('#' + id).disabled = on; });
  $('#cam-fps').disabled = on;
  $('#cam-count').textContent = on ? 'live' : '';
  if (!on && !cam.note) { const el = $('#cam-status'); el.textContent = sourcesReady() ? '' : sourceNeeds().audio && !sourceAudio() ? 'Pick an audio source for the lip syncer' : 'Pick a source face'; el.className = 'status-line'; }
}
async function camListDevices() {
  const sel = $('#cam-device');
  let devices = [];
  try { devices = (await navigator.mediaDevices.enumerateDevices()).filter(d => d.kind === 'videoinput'); } catch {}
  sel.replaceChildren(el('option', { value: '', textContent: 'Default camera' }), ...devices.filter(d => d.deviceId).map((d, i) => el('option', { value: d.deviceId, textContent: d.label || `Camera ${i + 1}` })));
  sel.value = devices.some(d => d.deviceId === cam.opts.device) ? cam.opts.device : '';
}
const camSave = () => localStorage.setItem('ff.cam', JSON.stringify(cam.opts));
const camConfig = () => ({ source_ids: sourcesUsed().map(s => s.id), settings: structuredClone(state.settings) });

async function startCam() {
  if (cam.active) return;
  if (!navigator.mediaDevices?.getUserMedia) return camNote('This browser cannot open a camera here (it needs localhost or https).', true);
  if (!sourcesReady()) return renderCam();
  cam.active = true; cam.ready = false; cam.started = false; cam.stats = []; cam.size = camSize(); cam.note = '';
  cam.limit = camThreads(); cam.minRtt = Infinity; cam.sent.clear();
  cam.busy = 'Starting camera…'; camNote('Starting camera…'); renderCam();
  const [w, h] = cam.size, video = { width: { ideal: w }, height: { ideal: h }, frameRate: { ideal: cam.opts.fps } };
  if (cam.opts.device) video.deviceId = { exact: cam.opts.device };
  let stream;
  try { stream = await navigator.mediaDevices.getUserMedia({ video, audio: false }); }
  catch (e) { cam.active = false; cam.busy = ''; camNote(`Camera unavailable: ${e.message || e.name}`, true); return renderCam(); }
  if (!cam.active) return stream.getTracks().forEach(t => t.stop());      // stopped while the permission prompt was open
  cam.stream = stream;
  const vid = $('#cam-video'); vid.srcObject = stream; vid.play().catch(() => {});
  $('#stage-cam').classList.remove('processed'); $('#cam-out').hidden = true;
  camListDevices();
  state.view = 'webcam'; state.userPickedTarget = true;
  cancelPreview();
  cam.busy = 'Connecting…'; camNote('Camera on · connecting to the server…');
  renderStage(); renderCam();
  camConnect();
  cam.tick = setInterval(camTick, 1000 / cam.opts.fps);
}

function camConnect() {
  const ws = cam.ws = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/api/webcam`);
  ws.binaryType = 'arraybuffer';
  ws.onopen = () => { cam.started = true; cam.inflight = 0; ws.send(JSON.stringify({ type: 'start', ...camConfig(), mode: cam.opts.mode, width: cam.size[0], height: cam.size[1], fps: cam.opts.fps })); };
  ws.onmessage = e => typeof e.data === 'string' ? camControl(JSON.parse(e.data)) : camFrame(e.data);
  ws.onclose = () => {
    if (cam.ws !== ws || !cam.active) return;
    cam.ready = false; cam.started = false; cam.busy = 'Reconnecting…'; camNote('Connection to the server lost — your camera keeps running', true); renderBadge();
    cam.retry = setTimeout(() => { if (cam.active) camConnect(); }, 1500);
  };
}

function camControl(m) {
  if (m.type === 'status' && m.state === 'loading') { cam.busy = cam.ready ? 'Applying changes…' : 'Loading models…'; camNote(cam.busy); }
  else if (m.type === 'status') {
    cam.ready = true; cam.busy = '';
    camNote(m.skipped?.length ? 'Skipped: ' + m.skipped.join('; ') : 'Streaming');
  } else if (m.type === 'error' && m.fatal) { stopCam(); camNote(m.message, true); renderCam(); }   // the content analyser ended the stream
  else if (m.type === 'error') { cam.busy = ''; camNote(m.message, true); }
  renderBadge();
}

function camTick() {
  const ws = cam.ws, vid = $('#cam-video'), now = performance.now();
  if (!cam.active || !cam.ready || !cam.started || ws?.readyState !== 1 || vid.readyState < 2 || !vid.videoWidth) return;
  if (cam.inflight > 0 && now - cam.lastReply > 3000 && now - cam.lastSend > 3000) cam.inflight = 0;   // a reply was lost
  if (cam.inflight >= camMaxInflight() || ws.bufferedAmount > (1 << 20)) return;
  const [w, h] = cam.size, grab = camTick.grab ||= document.createElement('canvas');
  grab.width = w; grab.height = h;
  const vw = vid.videoWidth, vh = vid.videoHeight, k = Math.max(w / vw, h / vh), sw = w / k, sh = h / k;   // cover-fit, like fit_cover_frame
  grab.getContext('2d').drawImage(vid, (vw - sw) / 2, (vh - sh) / 2, sw, sh, 0, 0, w, h);
  const seq = ++cam.seq; cam.inflight++; cam.lastSend = now; cam.sent.set(seq, now);
  if (cam.sent.size > 64) cam.sent.delete(cam.sent.keys().next().value);
  grab.toBlob(blob => {
    if (!blob || cam.ws !== ws || ws.readyState !== 1) { cam.inflight = Math.max(0, cam.inflight - 1); return; }
    const head = new Uint8Array(4); new DataView(head.buffer).setUint32(0, seq, true);
    ws.send(new Blob([head, blob]));
  }, 'image/jpeg', 0.85);
}

async function camFrame(buf) {
  if (buf.byteLength < 9) return;
  const dv = new DataView(buf), seq = dv.getUint32(0, true), kind = dv.getUint8(4), ms = dv.getUint32(5, true);
  cam.inflight = Math.max(0, cam.inflight - 1); cam.lastReply = performance.now();
  const sentAt = cam.sent.get(seq); cam.sent.delete(seq);
  if (kind === 1 && sentAt) camAdapt(cam.lastReply - sentAt);
  if (kind !== 1 || seq <= cam.drawn || !cam.active) return;
  cam.drawn = seq;
  const bmp = await createImageBitmap(new Blob([buf.slice(9)], { type: 'image/jpeg' })).catch(() => null);
  if (!bmp || seq < cam.drawn || !cam.active) return bmp?.close();
  const out = $('#cam-out');
  if (out.width !== bmp.width || out.height !== bmp.height) { out.width = bmp.width; out.height = bmp.height; }
  out.getContext('2d').drawImage(bmp, 0, 0); bmp.close();
  if (out.hidden) { out.hidden = false; $('#stage-cam').classList.add('processed'); }
  cam.stats.push({ t: performance.now(), ms }); if (cam.stats.length > 30) cam.stats.shift();
  if (!cam.busy) renderBadge();
}

function stopCam() {
  if (!cam.active) return;
  cam.active = false; cam.ready = false; cam.started = false; cam.busy = ''; cam.stats = [];
  clearInterval(cam.tick); clearTimeout(cam.retry); clearTimeout(cam.syncTimer);
  const ws = cam.ws; cam.ws = null; ws?.close();
  cam.stream?.getTracks().forEach(t => t.stop()); cam.stream = null;
  $('#cam-video').srcObject = null; $('#cam-out').hidden = true; $('#stage-cam').classList.remove('processed');
  cam.note = ''; $('#cam-status').textContent = '';
  if (state.view === 'webcam') state.view = state.preview ? 'preview' : 'target';
  renderStage(); renderCam(); schedulePreview();
}

/** Push changed settings / sources to the running session (debounced; the stream keeps running meanwhile). */
function camSync() {
  if (!cam.active) return;
  clearTimeout(cam.syncTimer);
  cam.syncTimer = setTimeout(() => { if (cam.active && cam.started && cam.ws?.readyState === 1) cam.ws.send(JSON.stringify({ type: 'settings', ...camConfig() })); }, 150);
}

(function buildCam() {
  const o = cam.opts;
  if (!CAM_RESOLUTIONS.includes(o.resolution)) o.resolution = '640x480';
  if (!CAM_MODES[o.mode]) o.mode = 'inline';
  $('#cam-resolution').replaceChildren(...CAM_RESOLUTIONS.map(r => el('option', { value: r, textContent: r })));
  $('#cam-mode').replaceChildren(...Object.entries(CAM_MODES).map(([k, v]) => el('option', { value: k, textContent: v })));
  $('#cam-resolution').value = o.resolution; $('#cam-mode').value = o.mode;
  $('#cam-fps').value = o.fps; $('#cam-fps-label').textContent = o.fps;
  $('#cam-device').onchange = e => { o.device = e.target.value; camSave(); };
  $('#cam-resolution').onchange = e => { o.resolution = e.target.value; camSave(); };
  $('#cam-mode').onchange = e => { o.mode = e.target.value; camSave(); };
  $('#cam-fps').oninput = e => { o.fps = parseInt(e.target.value, 10); $('#cam-fps-label').textContent = o.fps; camSave(); };
  addSliderReset($('#cam-fps'), 30);
  $('#cam-start').onclick = startCam;
  $('#cam-stop').onclick = stopCam;
  camListDevices();
  navigator.mediaDevices?.addEventListener?.('devicechange', camListDevices);
})();

/* ---------- job manager ---------- */
const JOB_STATUSES = ['drafted', 'queued', 'failed', 'completed'];
const allStoredJobs = () => JOB_STATUSES.flatMap(s => state.stored[s] || []);
const selectedJob = () => allStoredJobs().find(j => j.id === state.selectedJob);
const ago = iso => { if (!iso) return ''; const s = Math.max(0, (Date.now() - new Date(iso)) / 1000); return s < 60 ? 'just now' : s < 3600 ? `${Math.floor(s / 60)} min ago` : s < 86400 ? `${Math.floor(s / 3600)} h ago` : `${Math.floor(s / 86400)} d ago`; };

async function api(method, url, body) {
  const res = await fetch(url, { method, headers: body ? { 'content-type': 'application/json' } : {}, body: body ? JSON.stringify(body) : undefined });
  if (!res.ok) throw new Error((await res.text()) || res.statusText);
  return res;
}
function jobNote(message, error = false) { state.jobMessage = message; state.jobError = error; const m = $('#job-message'); m.textContent = message; m.className = 'status-line' + (error ? ' error' : ''); }
async function jobAction(label, fn) { try { await fn(); jobNote(label); } catch (e) { jobNote(e.message, true); } }

function stepRow(job, step) {
  const drafted = job.status === 'drafted';
  const acts = el('div', { className: 'acts' });
  if (step.output) acts.append(el('a', { href: `/api/job-files/${job.id}/${step.output}`, target: '_blank', rel: 'noopener', textContent: 'Open result' }));
  if (drafted) {
    const remove = el('button', { textContent: 'Remove', className: 'danger' });
    remove.onclick = () => jobAction('Step removed', () => api('DELETE', `/api/stored-jobs/${job.id}/steps/${step.index}`));
    const remix = el('button', { textContent: 'Remix', title: 'Add a step that works on this step’s result, using the processors you have selected now' });
    remix.onclick = () => jobAction('Remix step added', () => addStep(job.id, 'remix', step.index));
    const insert = el('button', { textContent: 'Insert before', title: 'Insert your current setup before this step' });
    insert.onclick = () => jobAction('Step inserted', () => addStep(job.id, 'insert', step.index));
    acts.append(insert, remix, remove);
  }
  const what = step.processors.map(p => p.replace(/_/g, ' ')).join(' + ');
  return el('li', {}, el('span', { className: 'idx', textContent: `#${step.index + 1}` }),
    el('span', { className: 'desc' }, el('span', { className: 'pill ' + step.status, textContent: step.status }), what, el('small', { textContent: `${step.target_name}${step.source_names.length ? '  ←  ' + step.source_names.join(', ') : ''}${step.output_path ? '  →  ' + step.output_path : ''}` })),
    acts);
}

function renderJobs() {
  const all = allStoredJobs();
  $('#jobs-count').textContent = all.length ? `${all.length}` : '';
  const sel = $('#job-select');
  if (!all.find(j => j.id === state.selectedJob)) state.selectedJob = (state.stored.drafted.at(-1) || all[0] || {}).id || '';
  sel.replaceChildren(...(all.length ? JOB_STATUSES.map(st => {
    const group = el('optgroup', { label: st }, ...(state.stored[st] || []).map(j => el('option', { value: j.id, textContent: `${j.id} · ${j.steps.length} step${j.steps.length === 1 ? '' : 's'}`, selected: j.id === state.selectedJob })));
    return group.children.length ? group : null;
  }).filter(Boolean) : [el('option', { value: '', textContent: 'No jobs yet' })]));
  sel.value = state.selectedJob;
  localStorage.setItem('ff.job', state.selectedJob);

  const job = selectedJob(), act = $('#job-actions');
  const btn = (text, fn, cls = '', disabled = false) => { const b = el('button', { textContent: text, className: cls, disabled }); b.onclick = fn; return b; };
  const buttons = [];
  if (job) {
    const running = state.jobs.some(j => j.id === 'job:' + job.id && ['queued', 'waiting_models', 'running'].includes(j.status));
    buttons.push(el('span', { className: 'pill ' + job.status, textContent: job.status }), el('span', { className: 'note', textContent: `updated ${ago(job.date_updated || job.date_created)}` }));
    if (job.status === 'drafted') buttons.push(btn('Submit', () => jobAction('Submitted — ready to run', () => api('POST', `/api/stored-jobs/${job.id}/submit`)), '', !job.steps.length));
    if (job.status === 'queued') buttons.push(btn(running ? 'Queued to run…' : 'Run', () => jobAction('Started', () => api('POST', `/api/stored-jobs/${job.id}/run`)), 'primary', running));
    if (job.status === 'failed') buttons.push(btn('Retry', () => jobAction('Retrying', () => api('POST', `/api/stored-jobs/${job.id}/retry`)), 'primary'));
    buttons.push(btn('Delete', () => { if (confirm(`Delete job ${job.id}?`)) jobAction('Deleted', () => api('DELETE', `/api/stored-jobs/${job.id}`)); }, 'danger', running));
  }
  act.replaceChildren(...buttons);
  $('#job-steps').replaceChildren(...(job ? job.steps.map(s => stepRow(job, s)) : []));
  $('#step-add').disabled = !(job && job.status === 'drafted');
  $('#jobs-submit-all').disabled = !state.stored.drafted.some(j => j.steps.length);
  $('#jobs-run-all').disabled = !state.stored.queued.length;
}

async function addStep(jobId, mode, index) {
  const s = state.settings;
  if (mode !== 'remix' && !state.target) throw new Error('Pick a target first.');
  if (!sourcesReady()) throw new Error(sourceNeeds().audio && !sourceAudio() ? 'Pick an audio source for the lip syncer first.' : 'Pick a source face first.');
  const body = { mode, index, source_ids: sourcesUsed().map(x => x.id), settings: structuredClone(s), output_path: $('#step-output').value.trim() || null };
  if (mode !== 'remix') body.target_id = state.target.id;
  await api('POST', `/api/stored-jobs/${jobId}/steps`, body);
}

$('#job-new').onclick = () => jobAction('Draft created', async () => {
  const name = $('#job-new-name').value.trim().replace(/\s+/g, '-');
  const res = await (await api('POST', '/api/stored-jobs', { id: name || null })).json();
  state.selectedJob = res.id; $('#job-new-name').value = '';
});
$('#job-select').onchange = e => { state.selectedJob = e.target.value; renderJobs(); };
$('#step-add').onclick = () => { const job = selectedJob(); if (job) jobAction('Step added', () => addStep(job.id, 'add')); };
$('#jobs-submit-all').onclick = () => jobAction('Submitted all drafts', () => api('POST', '/api/stored-jobs/submit-all'));
$('#jobs-run-all').onclick = () => jobAction('Started all queued jobs', () => api('POST', '/api/stored-jobs/run-all'));

/* ---------- benchmark ---------- */
const BENCH_RES = ['240p', '360p', '540p', '720p', '1080p', '1440p', '2160p'];
(function buildBench() {
  const host = $('#bench-res');
  BENCH_RES.forEach(r => {
    const chip = el('span', { className: 'chip', tabIndex: 0, role: 'checkbox', textContent: r });
    const toggle = () => { const on = state.benchRes.includes(r); if (on && state.benchRes.length === 1) return; state.benchRes = on ? state.benchRes.filter(x => x !== r) : BENCH_RES.filter(x => state.benchRes.includes(x) || x === r); localStorage.setItem('ff.benchRes', JSON.stringify(state.benchRes)); renderBench(); };
    chip.onclick = toggle; chip.onkeydown = e => { if (e.key === ' ' || e.key === 'Enter') { e.preventDefault(); toggle(); } };
    host.append(chip);
  });
  $('#bench-cycles').oninput = e => { $('#bench-cycles-label').textContent = e.target.value; };
  addSliderReset($('#bench-cycles'), 3);
  $('#bench-start').onclick = async () => {
    try {
      await api('POST', '/api/benchmark', { settings: structuredClone(state.settings), resolutions: state.benchRes, cycles: parseInt($('#bench-cycles').value, 10), mode: $('#bench-mode').value });
      $('#bench-status').className = 'status-line'; $('#bench-status').textContent = 'Queued…';
    } catch (e) { $('#bench-status').className = 'status-line error'; $('#bench-status').textContent = e.message; }
  };
  $('#bench-cancel').onclick = () => fetch('/api/jobs/benchmark/cancel', { method: 'POST' });
})();

function renderBench() {
  const b = state.bench, view = state.jobs.find(j => j.id === 'benchmark');
  const active = b.running || (view && ['queued', 'waiting_models', 'running'].includes(view.status));
  document.querySelectorAll('#bench-res .chip').forEach(c => { const on = state.benchRes.includes(c.textContent); c.classList.toggle('on', on); c.setAttribute('aria-checked', on); });
  $('#bench-start').hidden = !!active; $('#bench-cancel').hidden = !active;
  const st = $('#bench-status');
  if (b.error) { st.className = 'status-line error'; st.textContent = b.error; }
  else if (active) { st.className = 'status-line'; st.textContent = view && view.status === 'waiting_models' ? 'Loading models…' : (b.current ? `Running ${b.current}` : 'Queued…') + (view && view.status === 'running' ? ` · ${Math.round(view.progress * 100)}%` : ''); }
  else if (b.results.length) { st.className = 'status-line'; st.textContent = `Finished · ${b.mode} mode · ${b.processors.join(' + ')}`; }
  const rows = b.results, max = Math.max(1, ...rows.map(r => r.relative_fps));
  $('#bench-table').hidden = !rows.length;
  $('#bench-table tbody').replaceChildren(...rows.map(r => {
    const bar = el('span', { className: 'bar' }); bar.style.width = Math.round(r.relative_fps / max * 90) + 'px';
    return el('tr', {}, ...[r.resolution, r.frames, r.cycles, r.average_run + ' s', r.fastest_run + ' s', r.slowest_run + ' s'].map(v => el('td', { textContent: v })), el('td', {}, bar, `${r.relative_fps} fps`));
  }));
}

/* ---------- server events ---------- */
function connect() {
  const es = new EventSource('/api/events');
  es.addEventListener('readiness', e => { state.readiness = JSON.parse(e.data); renderReadiness(); renderRun(); renderQueue(); });
  es.addEventListener('jobs', e => {
    const server = JSON.parse(e.data), names = Object.fromEntries(state.jobs.map(j => [j.id, j.name]));
    const local = state.jobs.filter(j => !server.some(s => s.id === j.id) && j.status === 'queued' && !j.error);
    state.jobs = [...server.map(s => ({ ...s, name: s.name ?? names[s.id] })), ...local];
    const done = [...server].reverse().find(j => j.output);
    if (done && done.output !== state.seenOutput) { state.seenOutput = done.output; state.activeOutput = done.output; state.view = 'output'; renderStage(); }
    renderQueue(); renderJobs(); renderBench();
  });
  es.addEventListener('stored', e => { state.stored = JSON.parse(e.data); renderJobs(); });
  es.addEventListener('benchmark', e => { state.bench = JSON.parse(e.data); renderBench(); });
  es.onerror = () => { $('#readiness-label').textContent = 'Reconnecting…'; };
  es.onopen = syncSettings;
}

function render() { refreshers.forEach(f => f()); renderThumbs(); renderStage(); renderRun(); renderCam(); }
buildControls(); wireDrop('source'); wireDrop('target'); render(); connect();
