/**
 * Shared specs, release links, sampler lists, cache defaults,
 * and memory estimates for Better Diffusion UI.
 */

export const REPO_URL = 'https://github.com/OKTW-Network/Better-Diffusion-UI';
export const RELEASES_URL = `${REPO_URL}/releases`;
export const CI_ARTIFACTS_URL = `${REPO_URL}/actions/workflows/ci.yml?query=branch%3Amain+is%3Asuccess`;
export const LATEST_VERSION = '0.2.0';
export const LATEST_RELEASE_TAG = `v${LATEST_VERSION}`;
export const LATEST_RELEASE_URL = `${RELEASES_URL}/tag/${LATEST_RELEASE_TAG}`;

export const RELEASE_ASSETS = {
  windows: {
    filename: `better-diffusion-ui-${LATEST_VERSION}-windows-x64.zip`,
    url: `${RELEASES_URL}/download/${LATEST_RELEASE_TAG}/better-diffusion-ui-${LATEST_VERSION}-windows-x64.zip`,
  },
  linuxX64: {
    filename: `better-diffusion-ui-${LATEST_VERSION}-linux-x64.tar.gz`,
    url: `${RELEASES_URL}/download/${LATEST_RELEASE_TAG}/better-diffusion-ui-${LATEST_VERSION}-linux-x64.tar.gz`,
  },
  linuxArm64: {
    filename: `better-diffusion-ui-${LATEST_VERSION}-linux-arm64.tar.gz`,
    url: `${RELEASES_URL}/download/${LATEST_RELEASE_TAG}/better-diffusion-ui-${LATEST_VERSION}-linux-arm64.tar.gz`,
  },
} as const;

export type OffloadModeId = 'off' | 'model' | 'streaming' | 'sequential';

export interface ArchMemoryRow {
  id: string;
  label: string;
  noteZh: string;
  noteEn: string;
  vram: Record<OffloadModeId, [number, number]>; // [minGB, maxGB] at 1024x1024
  ramLabel: string;
}

export const ARCH_MEMORY_ROWS: ArchMemoryRow[] = [
  {
    id: 'sdxl',
    label: 'SDXL / SDXL (Split)',
    noteZh: '1024×1024，fp16 / bf16',
    noteEn: '1024×1024, fp16 / bf16',
    vram: { off: [8, 12], model: [6, 8], streaming: [4, 6], sequential: [3, 4] },
    ramLabel: '16 GB+',
  },
  {
    id: 'anima',
    label: 'Anima (2B / 2.9B)',
    noteZh: 'Standard 與 Turbo 變體',
    noteEn: 'Standard and Turbo variants',
    vram: { off: [8, 12], model: [6, 8], streaming: [4, 6], sequential: [3, 4] },
    ramLabel: '16 GB+',
  },
  {
    id: 'anima_3_8b',
    label: 'Anima 3.8B',
    noteZh: '進階版（搭配 Qwen3.5-4B）',
    noteEn: 'Expanded model with Qwen3.5-4B',
    vram: { off: [20, 24], model: [12, 12], streaming: [6, 8], sequential: [4, 6] },
    ramLabel: '32 GB+',
  },
  {
    id: 'moss_quant',
    label: 'MOSS-Image (Quant)',
    noteZh: 'Unsloth 預量化版本',
    noteEn: 'Unsloth prequantized builds',
    vram: { off: [20, 24], model: [12, 16], streaming: [6, 8], sequential: [4, 6] },
    ramLabel: '32 GB+',
  },
  {
    id: 'moss_full',
    label: 'MOSS-Image (Full bf16)',
    noteZh: '完整 bf16 權重',
    noteEn: 'Full bf16 weights',
    vram: { off: [32, 32], model: [20, 24], streaming: [6, 8], sequential: [4, 6] },
    ramLabel: '48–64 GB',
  },
  {
    id: 'krea2_quant',
    label: 'Krea 2 (Quant)',
    noteZh: '量化版權重（需手動下載）',
    noteEn: 'Quantized weights (manual download)',
    vram: { off: [24, 28], model: [16, 20], streaming: [6, 8], sequential: [4, 6] },
    ramLabel: '32 GB+',
  },
  {
    id: 'krea2_full',
    label: 'Krea 2 (Full)',
    noteZh: '完整權重（需手動下載）',
    noteEn: 'Full weights (manual download)',
    vram: { off: [40, 48], model: [32, 32], streaming: [6, 8], sequential: [4, 6] },
    ramLabel: '64 GB+',
  },
  {
    id: 'z_image',
    label: 'Z-Image (Base / Turbo)',
    noteZh: '官方 Turbo 為 fp32（約 24.6 GB）',
    noteEn: 'Official Turbo is fp32 (~24.6 GB)',
    vram: { off: [24, 24], model: [16, 16], streaming: [4, 6], sequential: [3, 5] },
    ramLabel: '32 GB+',
  },
];

export interface SamplerEntry {
  name: string;
  kind: 'ODE' | 'SDE';
  vPredOk?: boolean;
  callsPerStep: string;
  schedules: string[];
  noteZh: string;
  noteEn: string;
}

const SDXL_SIGMA = ['Automatic', 'Karras', 'Exponential', 'Beta', 'SGM Uniform'];
const SDXL_SPACING = ['Automatic', 'SGM Uniform'];
const FLOW_SCHEDULES = ['Simple', 'Karras', 'Exponential', 'Beta'];

export const SDXL_SAMPLERS: SamplerEntry[] = [
  { name: 'Euler a', kind: 'SDE', vPredOk: true, callsPerStep: '1', schedules: SDXL_SPACING, noteZh: 'SDXL 預設，每步加入些許隨機變化，畫面自然生動。', noteEn: 'SDXL default; adds slight noise per step for natural variation.' },
  { name: 'Euler', kind: 'ODE', vPredOk: true, callsPerStep: '1', schedules: SDXL_SIGMA, noteZh: '穩定輕快的經典確定性取樣器，適合搭配快取加速。', noteEn: 'Clean, predictable classic solver; pairs well with caching.' },
  { name: 'LMS', kind: 'ODE', vPredOk: false, callsPerStep: '1', schedules: SDXL_SIGMA, noteZh: '經典多步取樣器，不適用於 v-prediction 模型。', noteEn: 'Classic multistep solver; not available for v-prediction models.' },
  { name: 'Heun', kind: 'ODE', vPredOk: false, callsPerStep: '2', schedules: SDXL_SIGMA, noteZh: '每步運算兩次，較為精準，但耗時約為單次取樣器的兩倍。不支援 v-prediction。', noteEn: 'Two evaluations per step; more accurate at ~2× cost, no v-prediction.' },
  { name: 'DPM2', kind: 'ODE', vPredOk: false, callsPerStep: '2', schedules: SDXL_SIGMA, noteZh: '每步運算兩次，畫面穩定但耗時較長。不支援 v-prediction。', noteEn: 'Two evaluations per step for steady results at ~2× cost; no v-prediction.' },
  { name: 'DPM2 a', kind: 'SDE', vPredOk: false, callsPerStep: '2', schedules: SDXL_SIGMA, noteZh: 'DPM2 的隨機變化版，每步運算兩次，不支援 v-prediction。', noteEn: 'Stochastic variant of DPM2 at ~2× cost per step; no v-prediction.' },
  { name: 'DPM++ 2S', kind: 'ODE', vPredOk: false, callsPerStep: '1', schedules: ['Automatic', 'Karras', 'Exponential', 'Beta'], noteZh: '單步二階確定性 DPM++，不支援 SGM Uniform 與 v-prediction。', noteEn: 'Single-step 2nd-order DPM++; excludes SGM Uniform and v-prediction.' },
  { name: 'DPM++ SDE', kind: 'SDE', vPredOk: false, callsPerStep: '2', schedules: SDXL_SIGMA, noteZh: '質感細膩，但每步運算兩次、速度較慢，不支援 v-prediction。', noteEn: 'Rich textures at ~2× cost per step; no v-prediction.' },
  { name: 'DPM++ 2M', kind: 'ODE', vPredOk: true, callsPerStep: '1', schedules: SDXL_SIGMA, noteZh: '速度快且收斂穩定，寫實與插畫皆為熱門選擇。', noteEn: 'Fast, reliable choice for both realistic and illustrated styles.' },
  { name: 'DPM++ 2M SDE', kind: 'SDE', vPredOk: true, callsPerStep: '1', schedules: SDXL_SIGMA, noteZh: '兼具速度與細節質感的熱門隨機取樣器。', noteEn: 'Popular stochastic sampler with a good balance of speed and detail.' },
  { name: 'DPM++ 2M SDE Heun', kind: 'SDE', vPredOk: true, callsPerStep: '1', schedules: SDXL_SIGMA, noteZh: '在隨機多步法上加入額外校正，細節表現更平順。', noteEn: 'Adds a correction step to DPM++ 2M SDE for smoother results.' },
  { name: 'DPM++ 3M SDE', kind: 'SDE', vPredOk: true, callsPerStep: '1', schedules: SDXL_SIGMA, noteZh: '高階隨機多步取樣器，適合中高步數追求豐富細節。', noteEn: 'Higher-order stochastic solver suited for medium-to-high step counts.' },
  { name: 'DEIS', kind: 'ODE', vPredOk: false, callsPerStep: '1', schedules: SDXL_SIGMA, noteZh: '收斂較快的確定性多步取樣器，不支援 v-prediction。', noteEn: 'Fast-converging deterministic multistep solver; no v-prediction.' },
  { name: 'SA-Solver', kind: 'SDE', vPredOk: false, callsPerStep: '1', schedules: ['Automatic', 'Karras', 'Exponential', 'SGM Uniform'], noteZh: '隨機多步取樣器，已停用較易失真的 Beta 排程，不支援 v-prediction。', noteEn: 'Stochastic multistep solver; Beta excluded for stability, no v-prediction.' },
  { name: 'ER SDE', kind: 'SDE', vPredOk: true, callsPerStep: '1', schedules: SDXL_SIGMA, noteZh: '線條乾淨、紋理自然的隨機取樣器。', noteEn: 'Stochastic solver producing crisp lines and natural textures.' },
  { name: 'RES Multistep', kind: 'ODE', vPredOk: true, callsPerStep: '1', schedules: SDXL_SIGMA, noteZh: '細膩穩定的確定性多步取樣器，適合搭配快取加速。', noteEn: 'Smooth deterministic multistep solver; pairs well with caching.' },
  { name: 'RES Multistep SDE', kind: 'SDE', vPredOk: true, callsPerStep: '1', schedules: SDXL_SIGMA, noteZh: 'RES 多步法的隨機版，細節變化更豐富。', noteEn: 'Stochastic RES multistep variant for richer texture variation.' },
  { name: 'RES 3M', kind: 'ODE', vPredOk: true, callsPerStep: '1', schedules: SDXL_SIGMA, noteZh: '參考更多先前步驟的 RES 確定性取樣器。', noteEn: 'Higher-history deterministic RES multistep solver.' },
  { name: 'RES 2S', kind: 'ODE', vPredOk: true, callsPerStep: '2', schedules: SDXL_SIGMA, noteZh: '每步運算兩次，單步精準度更高但耗時加倍。', noteEn: 'Two evaluations per step for higher per-step accuracy at ~2× cost.' },
  { name: 'RES 3S', kind: 'ODE', vPredOk: true, callsPerStep: '3', schedules: SDXL_SIGMA, noteZh: '每步運算三次，細節非常精準但耗時約為三倍。', noteEn: 'Three evaluations per step for high precision at ~3× cost.' },
  { name: 'UniPC', kind: 'ODE', vPredOk: true, callsPerStep: '1', schedules: SDXL_SIGMA, noteZh: '經典的確定性取樣器，低步數下也能穩定收斂。', noteEn: 'Classic deterministic solver that converges well in fewer steps.' },
  { name: 'DDIM', kind: 'ODE', vPredOk: true, callsPerStep: '1', schedules: SDXL_SPACING, noteZh: '經典的確定性取樣器，表現平穩、容易重現。', noteEn: 'Classic deterministic solver with predictable reproduction.' },
  { name: 'DDPM', kind: 'SDE', vPredOk: true, callsPerStep: '1', schedules: SDXL_SPACING, noteZh: '早期擴散模型常用的隨機取樣器。', noteEn: 'Original stochastic diffusion sampler.' },
  { name: 'PLMS', kind: 'ODE', vPredOk: false, callsPerStep: '1', schedules: SDXL_SPACING, noteZh: '傳統確定性多步取樣器，不支援 v-prediction。', noteEn: 'Traditional deterministic multistep solver; no v-prediction.' },
  { name: 'LCM', kind: 'SDE', vPredOk: true, callsPerStep: '1', schedules: SDXL_SPACING, noteZh: '專為 LCM 蒸餾模型與 LoRA 設計，適合極低步數生成。', noteEn: 'Designed for LCM distilled models and LoRAs at very low steps.' },
  { name: 'TCD', kind: 'SDE', vPredOk: true, callsPerStep: '1', schedules: SDXL_SPACING, noteZh: '專為低步數一致性蒸餾模型與 LoRA 設計。', noteEn: 'Designed for few-step consistency distilled models and LoRAs.' },
];

const MOSS_NATIVE = new Set(['Euler', 'Euler a', 'Heun', 'DPM++ 2S', 'DEIS', 'ER SDE', 'RES 2S', 'RES 3S', 'LCM']);

export const FLOW_SAMPLERS: SamplerEntry[] = [
  { name: 'Euler', kind: 'ODE', callsPerStep: '1', schedules: FLOW_SCHEDULES, noteZh: 'Anima Turbo、MOSS-Image、Krea 2 與 Z-Image 預設。', noteEn: 'Default for Anima Turbo, MOSS-Image, Krea 2, and Z-Image.' },
  { name: 'Euler a', kind: 'SDE', callsPerStep: '1', schedules: FLOW_SCHEDULES, noteZh: '每步加入隨機雜訊的 Flow 版 Euler。', noteEn: 'Stochastic ancestral Euler for flow models.' },
  { name: 'Heun', kind: 'ODE', callsPerStep: '2', schedules: FLOW_SCHEDULES, noteZh: '每步運算兩次，較精準但耗時約為兩倍。', noteEn: 'Two evaluations per step for higher accuracy at ~2× cost.' },
  { name: 'DPM++ 2S', kind: 'ODE', callsPerStep: '1', schedules: FLOW_SCHEDULES, noteZh: '單步二階確定性 DPM++。', noteEn: 'Single-step 2nd-order deterministic DPM++.' },
  { name: 'DPM++ 2M', kind: 'ODE', callsPerStep: '1', schedules: FLOW_SCHEDULES, noteZh: '速度快且穩定的常用多步取樣器。', noteEn: 'Fast, steady multistep sampler.' },
  { name: 'DPM++ 2M SDE', kind: 'SDE', callsPerStep: '1', schedules: FLOW_SCHEDULES, noteZh: '速度與紋理細節兼具的隨機多步取樣器。', noteEn: 'Stochastic multistep balancing speed and texture.' },
  { name: 'DPM++ 2M SDE Heun', kind: 'SDE', callsPerStep: '1', schedules: FLOW_SCHEDULES, noteZh: '加入額外校正步驟的隨機多步取樣器。', noteEn: 'Stochastic multistep with an extra correction step.' },
  { name: 'DPM++ 3M SDE', kind: 'SDE', callsPerStep: '1', schedules: FLOW_SCHEDULES, noteZh: '高階隨機多步取樣器，適合中高步數生成。', noteEn: 'Higher-order stochastic solver for medium-to-high step counts.' },
  { name: 'DEIS', kind: 'ODE', callsPerStep: '1', schedules: FLOW_SCHEDULES, noteZh: '收斂迅速的確定性多步取樣器。', noteEn: 'Fast-converging deterministic multistep solver.' },
  { name: 'SA-Solver', kind: 'SDE', callsPerStep: '1', schedules: FLOW_SCHEDULES, noteZh: '細節自然的隨機多步取樣器。', noteEn: 'Stochastic multistep solver for natural detail.' },
  { name: 'ER SDE', kind: 'SDE', callsPerStep: '1', schedules: FLOW_SCHEDULES, noteZh: 'Anima (Standard) 預設，線條乾淨且細節豐富。', noteEn: 'Default for Anima (Standard); clean lines and rich texture.' },
  { name: 'RES Multistep', kind: 'ODE', callsPerStep: '1', schedules: FLOW_SCHEDULES, noteZh: 'Anima 3.8B 預設（建議搭配 Beta 排程）。', noteEn: 'Default for Anima 3.8B (recommended with Beta schedule).' },
  { name: 'RES Multistep SDE', kind: 'SDE', callsPerStep: '1', schedules: FLOW_SCHEDULES, noteZh: 'RES 多步法的隨機版，畫面質感更有變化。', noteEn: 'Stochastic RES multistep with more texture variation.' },
  { name: 'RES 3M', kind: 'ODE', callsPerStep: '1', schedules: FLOW_SCHEDULES, noteZh: '參考較多歷史步驟的確定性 RES 取樣器。', noteEn: 'Higher-history deterministic RES multistep solver.' },
  { name: 'RES 2S', kind: 'ODE', callsPerStep: '2', schedules: FLOW_SCHEDULES, noteZh: '每步運算兩次，精準度高但耗時約為兩倍。', noteEn: 'Two evaluations per step for higher precision at ~2× cost.' },
  { name: 'RES 3S', kind: 'ODE', callsPerStep: '3', schedules: FLOW_SCHEDULES, noteZh: '每步運算三次，細節精準但耗時約為三倍。', noteEn: 'Three evaluations per step for precision at ~3× cost.' },
  { name: 'UniPC', kind: 'ODE', callsPerStep: '1', schedules: FLOW_SCHEDULES, noteZh: '低步數表現穩定的確定性多步取樣器。', noteEn: 'Deterministic multistep solver reliable at fewer steps.' },
  { name: 'LCM', kind: 'SDE', callsPerStep: '1', schedules: FLOW_SCHEDULES, noteZh: '適用於低步數蒸餾模型。', noteEn: 'Intended for few-step distilled models.' },
];

export const MOSS_AUTOMATIC_DISABLED = FLOW_SAMPLERS.filter((s) => !MOSS_NATIVE.has(s.name)).map((s) => s.name);

export type CacheMethodId =
  | 'seacache'
  | 'easycache'
  | 'speckcast'
  | 'teacache'
  | 'spectrum'
  | 'hicache'
  | 'taylorseer'
  | 'deepcache';

export interface CacheMethodSpec {
  id: CacheMethodId;
  name: string;
  mode: 'feature' | 'output';
  gateType: 'adaptive' | 'interval' | 'growing';
  sdxlOnly?: boolean;
  summaryZh: string;
  summaryEn: string;
}

export const CACHE_METHODS: CacheMethodSpec[] = [
  {
    id: 'seacache',
    name: 'SeaCache',
    mode: 'feature',
    gateType: 'adaptive',
    summaryZh: '預設方法。先濾除雜訊再估計每一步的變化，累積超過門檻才完整計算，對各種社群微調模型都相當穩定。',
    summaryEn: 'Default method. Filters out noise before estimating step changes and adapts reliably across community finetunes.',
  },
  {
    id: 'easycache',
    name: 'EasyCache',
    mode: 'feature',
    gateType: 'adaptive',
    summaryZh: '從前幾步的輸入與輸出估計變化，累積超過門檻才完整計算，設定簡單直覺。',
    summaryEn: 'Estimates step change from earlier inputs and outputs, running a full step once the total exceeds the threshold.',
  },
  {
    id: 'speckcast',
    name: 'SpecKCast',
    mode: 'output',
    gateType: 'adaptive',
    summaryZh: '跳過的步驟完全不執行模型，直接預測輸出結果。預測風險超過門檻時，才重新完整計算。',
    summaryEn: 'Skips the entire denoiser on cached steps and forecasts the output directly until predicted risk passes the threshold.',
  },
  {
    id: 'teacache',
    name: 'TeaCache',
    mode: 'feature',
    gateType: 'adaptive',
    summaryZh: '從時間步估計變化，累積超過門檻才完整計算，並支援依單一模型校準來提升準確度。',
    summaryEn: 'Estimates change from the timestep and runs a full step once the accumulated total crosses the threshold; calibratable per model.',
  },
  {
    id: 'spectrum',
    name: 'Spectrum',
    mode: 'feature',
    gateType: 'growing',
    summaryZh: '從先前步驟預測特徵變化，且跳過的間隔會隨生成進度逐漸拉長。',
    summaryEn: 'Predicts features from earlier steps while gradually increasing the interval between full runs.',
  },
  {
    id: 'hicache',
    name: 'HiCache',
    mode: 'feature',
    gateType: 'interval',
    summaryZh: '依固定間隔完整計算，其餘步驟以較穩定的外推方式預測特徵。',
    summaryEn: 'Runs the full model at a fixed interval and extrapolates skipped steps with a steadier curve than TaylorSeer.',
  },
  {
    id: 'taylorseer',
    name: 'TaylorSeer',
    mode: 'feature',
    gateType: 'interval',
    summaryZh: '依固定間隔完整計算，從先前步驟外推後續特徵變化。',
    summaryEn: 'Runs the full model at a fixed interval and extrapolates skipped steps from earlier features.',
  },
  {
    id: 'deepcache',
    name: 'DeepCache',
    mode: 'feature',
    gateType: 'interval',
    sdxlOnly: true,
    summaryZh: 'SDXL / SDXL (Split) 限定。沿用深層特徵，跳步時只重新計算較淺層的部分。',
    summaryEn: 'SDXL / SDXL (Split) only. Reuses deeper features and recomputes only the shallower layers on skipped steps.',
  },
];

export interface CacheArchDefault {
  id: string;
  label: string;
  stepsDefault: number;
  warmup: number;
  tail: number;
}

export const CACHE_ARCH_DEFAULTS: CacheArchDefault[] = [
  { id: 'sdxl', label: 'SDXL / SDXL (Split)', stepsDefault: 25, warmup: 6, tail: 1 },
  { id: 'anima_std', label: 'Anima (Standard)', stepsDefault: 30, warmup: 6, tail: 1 },
  { id: 'anima_turbo', label: 'Anima (Turbo)', stepsDefault: 8, warmup: 3, tail: 1 },
  { id: 'anima_3_8b', label: 'Anima 3.8B', stepsDefault: 30, warmup: 6, tail: 1 },
  { id: 'moss_image', label: 'MOSS-Image', stepsDefault: 50, warmup: 10, tail: 1 },
  { id: 'krea2_raw', label: 'Krea 2 (Raw)', stepsDefault: 28, warmup: 6, tail: 1 },
  { id: 'krea2_turbo', label: 'Krea 2 (Turbo)', stepsDefault: 8, warmup: 3, tail: 1 },
  { id: 'z_image_base', label: 'Z-Image (Base)', stepsDefault: 28, warmup: 10, tail: 1 },
  { id: 'z_image_turbo', label: 'Z-Image (Turbo)', stepsDefault: 8, warmup: 3, tail: 1 },
];
