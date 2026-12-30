/**
 * Single source of truth for Better Diffusion UI v0.2.0 specs, samplers,
 * cache algorithms, and offload memory estimates.
 * Values mirror backend/better_diffusion_ui/ and README.md.
 */

export const REPO_URL = 'https://github.com/OKTW-Network/Better-Diffusion-UI';
export const RELEASES_URL = `${REPO_URL}/releases`;
export const LATEST_VERSION = '0.2.0';
export const LATEST_RELEASE_TAG = `v${LATEST_VERSION}`;
export const LATEST_RELEASE_URL = `${RELEASES_URL}/tag/${LATEST_RELEASE_TAG}`;

export const RELEASE_ASSETS = {
  windows: {
    filename: `better-diffusion-ui-${LATEST_VERSION}-windows-x64.zip`,
    url: `${RELEASES_URL}/download/${LATEST_RELEASE_TAG}/better-diffusion-ui-${LATEST_VERSION}-windows-x64.zip`,
    launchers: ['setup.bat', 'start.bat', 'start-lan.bat'],
  },
  linuxX64: {
    filename: `better-diffusion-ui-${LATEST_VERSION}-linux-x64.tar.gz`,
    url: `${RELEASES_URL}/download/${LATEST_RELEASE_TAG}/better-diffusion-ui-${LATEST_VERSION}-linux-x64.tar.gz`,
    launchers: ['setup.sh', 'start.sh', 'start-lan.sh'],
  },
  linuxArm64: {
    filename: `better-diffusion-ui-${LATEST_VERSION}-linux-arm64.tar.gz`,
    url: `${RELEASES_URL}/download/${LATEST_RELEASE_TAG}/better-diffusion-ui-${LATEST_VERSION}-linux-arm64.tar.gz`,
    launchers: ['setup.sh', 'start.sh', 'start-lan.sh'],
  },
} as const;

export type OffloadModeId = 'off' | 'model' | 'streaming' | 'sequential';

export interface ArchMemoryRow {
  id: string;
  label: string;
  noteZh: string;
  noteEn: string;
  vram: Record<OffloadModeId, [number, number]>; // [minGB, maxGB] at 1024x1024
  ramMin: number;
  ramMax: number;
  ramPinnedNoteZh: string;
  ramPinnedNoteEn: string;
}

export const ARCH_MEMORY_ROWS: ArchMemoryRow[] = [
  {
    id: 'sdxl',
    label: 'SDXL / SDXL (Split)',
    noteZh: '1024×1024，fp16 / bf16',
    noteEn: '1024×1024, fp16 / bf16',
    vram: { off: [8, 12], model: [6, 8], streaming: [4, 6], sequential: [3, 4] },
    ramMin: 16,
    ramMax: 16,
    ramPinnedNoteZh: '16 GB+ 建議；Streaming 會將整個模型打包進多塊共享 pinned RAM 緩衝區（減少對齊膨脹）',
    ramPinnedNoteEn: '16 GB+ recommended; Streaming packs the full model into shared pinned-RAM buffers (reduces rounding bloat)',
  },
  {
    id: 'anima',
    label: 'Anima (2B / 2.9B)',
    noteZh: '含 Standard 與 Turbo 變體',
    noteEn: 'Standard and Turbo variants',
    vram: { off: [8, 12], model: [6, 8], streaming: [4, 6], sequential: [3, 4] },
    ramMin: 16,
    ramMax: 16,
    ramPinnedNoteZh: '16 GB+ 建議（與 Anima 3.8B 共用 text_encoder 與 vae）',
    ramPinnedNoteEn: '16 GB+ recommended (shares text_encoder & vae with Anima 3.8B)',
  },
  {
    id: 'anima_3_8b',
    label: 'Anima 3.8B',
    noteZh: '52-block DiT + Qwen3.5-4B',
    noteEn: '52-block DiT + Qwen3.5-4B',
    vram: { off: [20, 24], model: [12, 12], streaming: [6, 8], sequential: [4, 6] },
    ramMin: 32,
    ramMax: 32,
    ramPinnedNoteZh: '32 GB+ 建議；Qwen3.5-4B 在 Streaming 下使用 block_level 卸載',
    ramPinnedNoteEn: '32 GB+ recommended; Qwen3.5-4B uses block_level offload in Streaming',
  },
  {
    id: 'moss_quant',
    label: 'MOSS-Image (Quant)',
    noteZh: 'Unsloth INT8 / FP8 預量化',
    noteEn: 'Unsloth INT8 / FP8 prequantized',
    vram: { off: [20, 24], model: [12, 16], streaming: [6, 8], sequential: [4, 6] },
    ramMin: 32,
    ramMax: 32,
    ramPinnedNoteZh: '32 GB+ 建議；SLG 啟用時會增加第 3 個分支運算',
    ramPinnedNoteEn: '32 GB+ recommended; enabling SLG adds a 3rd guidance branch',
  },
  {
    id: 'moss_full',
    label: 'MOSS-Image (Full bf16)',
    noteZh: '完整 bf16 權重',
    noteEn: 'Full bf16 weights',
    vram: { off: [32, 32], model: [20, 24], streaming: [6, 8], sequential: [4, 6] },
    ramMin: 48,
    ramMax: 64,
    ramPinnedNoteZh: '48–64 GB 建議；Sequential 不鎖定 pinned RAM 可減輕記憶體壓力',
    ramPinnedNoteEn: '48–64 GB recommended; Sequential skips pinning to reduce RAM lock',
  },
  {
    id: 'krea2_quant',
    label: 'Krea 2 (Quant)',
    noteZh: '量化版權重（需手動取得）',
    noteEn: 'Quantized weights (manual download)',
    vram: { off: [24, 28], model: [16, 20], streaming: [6, 8], sequential: [4, 6] },
    ramMin: 32,
    ramMax: 32,
    ramPinnedNoteZh: '32 GB+ 建議；分支依序執行降低峰值',
    ramPinnedNoteEn: '32 GB+ recommended; guidance branches run sequentially',
  },
  {
    id: 'krea2_full',
    label: 'Krea 2 (Full)',
    noteZh: '完整權重（需手動取得）',
    noteEn: 'Full weights (manual download)',
    vram: { off: [40, 48], model: [32, 32], streaming: [6, 8], sequential: [4, 6] },
    ramMin: 64,
    ramMax: 64,
    ramPinnedNoteZh: '64 GB+ 建議；消費級顯卡建議搭配 Streaming 或量化版',
    ramPinnedNoteEn: '64 GB+ recommended; use Streaming or quantized weights on consumer GPUs',
  },
  {
    id: 'z_image',
    label: 'Z-Image (Base / Turbo)',
    noteZh: 'Turbo 官方為 fp32（約 24.6 GB）',
    noteEn: 'Official Turbo is fp32 (~24.6 GB)',
    vram: { off: [24, 24], model: [16, 16], streaming: [4, 6], sequential: [3, 5] },
    ramMin: 32,
    ramMax: 32,
    ramPinnedNoteZh: '32 GB+ 建議；Turbo 官方 fp32 載入約需 25 GB RAM',
    ramPinnedNoteEn: '32 GB+ recommended; official fp32 Turbo needs ~25 GB RAM to load',
  },
];

export interface SamplerEntry {
  name: string;
  family: 'sdxl' | 'flow';
  kind: 'ODE' | 'SDE';
  stepType: 'single' | 'multi' | 'runge-kutta' | 'distilled';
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
  { name: 'Euler a', family: 'sdxl', kind: 'SDE', stepType: 'single', vPredOk: true, callsPerStep: '1', schedules: SDXL_SPACING, noteZh: 'SDXL 預設；每步加入隨機雜訊，創意變化度高。', noteEn: 'SDXL default; adds ancestral noise per step for creative variation.' },
  { name: 'Euler', family: 'sdxl', kind: 'ODE', stepType: 'single', vPredOk: true, callsPerStep: '1', schedules: SDXL_SIGMA, noteZh: '最基礎穩定的一階確定性求解器。', noteEn: 'Baseline first-order deterministic solver.' },
  { name: 'LMS', family: 'sdxl', kind: 'ODE', stepType: 'multi', vPredOk: false, callsPerStep: '1', schedules: SDXL_SIGMA, noteZh: '線性多步法；不支援 v-prediction。', noteEn: 'Linear multistep solver; no v-prediction support.' },
  { name: 'Heun', family: 'sdxl', kind: 'ODE', stepType: 'runge-kutta', vPredOk: false, callsPerStep: '2', schedules: SDXL_SIGMA, noteZh: '二階預測校正，每步 2 次模型呼叫，較精準。', noteEn: 'Second-order predictor-corrector; 2 model calls per step.' },
  { name: 'DPM2', family: 'sdxl', kind: 'ODE', stepType: 'runge-kutta', vPredOk: false, callsPerStep: '2', schedules: SDXL_SIGMA, noteZh: 'K-diffusion 二階確定性採樣器。', noteEn: 'Second-order deterministic k-diffusion solver.' },
  { name: 'DPM2 a', family: 'sdxl', kind: 'SDE', stepType: 'runge-kutta', vPredOk: false, callsPerStep: '2', schedules: SDXL_SIGMA, noteZh: 'DPM2 的祖先隨機版本。', noteEn: 'Ancestral stochastic variant of DPM2.' },
  { name: 'DPM++ 2S', family: 'sdxl', kind: 'ODE', stepType: 'runge-kutta', vPredOk: false, callsPerStep: '2', schedules: ['Automatic', 'Karras', 'Exponential', 'Beta'], noteZh: '單步二階 DPM++；不含 SGM Uniform。', noteEn: 'Single-step second-order DPM++; excludes SGM Uniform.' },
  { name: 'DPM++ SDE', family: 'sdxl', kind: 'SDE', stepType: 'runge-kutta', vPredOk: false, callsPerStep: '2', schedules: SDXL_SIGMA, noteZh: '隨機二階 DPM++，細節豐富但隨步數收斂較慢。', noteEn: 'Stochastic 2nd-order DPM++; rich texture, slower exact convergence.' },
  { name: 'DPM++ 2M', family: 'sdxl', kind: 'ODE', stepType: 'multi', vPredOk: true, callsPerStep: '1', schedules: SDXL_SIGMA, noteZh: '高效率二階多步法，寫實與動漫皆常用。', noteEn: 'Fast 2nd-order multistep workhorse for general use.' },
  { name: 'DPM++ 2M SDE', family: 'sdxl', kind: 'SDE', stepType: 'multi', vPredOk: true, callsPerStep: '1', schedules: SDXL_SIGMA, noteZh: '速度與質感兼顧的隨機多步採樣器。', noteEn: 'Popular stochastic multistep balancing speed and detail.' },
  { name: 'DPM++ 2M SDE Heun', family: 'sdxl', kind: 'SDE', stepType: 'runge-kutta', vPredOk: true, callsPerStep: '2', schedules: SDXL_SIGMA, noteZh: '結合 Heun 校正，對隨機步數更穩。', noteEn: 'Adds Heun correction for steadier SDE trajectories.' },
  { name: 'DPM++ 3M SDE', family: 'sdxl', kind: 'SDE', stepType: 'multi', vPredOk: true, callsPerStep: '1', schedules: SDXL_SIGMA, noteZh: '修正 diffusers D2 權重誤差（O(1) 偏差）的三階 SDE。', noteEn: '3rd-order SDE with fixed D2 weight (removes O(1) drift).' },
  { name: 'DEIS', family: 'sdxl', kind: 'ODE', stepType: 'multi', vPredOk: false, callsPerStep: '1', schedules: SDXL_SIGMA, noteZh: '指數積分多步求解器；不支援 v-prediction。', noteEn: 'Exponential integrator multistep; no v-prediction.' },
  { name: 'SA-Solver', family: 'sdxl', kind: 'SDE', stepType: 'multi', vPredOk: false, callsPerStep: '1', schedules: ['Automatic', 'Karras', 'Exponential', 'SGM Uniform'], noteZh: '排除 Beta 排程（低步數時過衝遠大於 Karras）。', noteEn: 'Excludes Beta (severe overshoot at low step counts vs Karras).' },
  { name: 'ER SDE', family: 'sdxl', kind: 'SDE', stepType: 'multi', vPredOk: true, callsPerStep: '1', schedules: SDXL_SIGMA, noteZh: '移植自 ER-SDE-Solver-3（arXiv 2309.06169），線性與細節自然。', noteEn: 'Ported ER-SDE-Solver-3 (arXiv 2309.06169); crisp, natural detail.' },
  { name: 'RES Multistep', family: 'sdxl', kind: 'ODE', stepType: 'multi', vPredOk: true, callsPerStep: '1', schedules: SDXL_SIGMA, noteZh: 'Refined Exponential Solver（history=2, η=0）。', noteEn: 'Refined Exponential Solver (history=2, η=0).' },
  { name: 'RES Multistep SDE', family: 'sdxl', kind: 'SDE', stepType: 'multi', vPredOk: true, callsPerStep: '1', schedules: SDXL_SIGMA, noteZh: 'RES 多步隨機版（固定 η=1.0）。', noteEn: 'Stochastic RES multistep (fixed η=1.0).' },
  { name: 'RES 3M', family: 'sdxl', kind: 'ODE', stepType: 'multi', vPredOk: true, callsPerStep: '1', schedules: SDXL_SIGMA, noteZh: '三階歷史 RES（history=3, η=0）。', noteEn: '3rd-order history RES (history=3, η=0).' },
  { name: 'RES 2S', family: 'sdxl', kind: 'ODE', stepType: 'runge-kutta', vPredOk: true, callsPerStep: '2', schedules: SDXL_SIGMA, noteZh: '二階單步 RES（c=(0, 0.5)），每步 2 次呼叫。', noteEn: '2-stage single-step RES (c=(0, 0.5)); 2 calls per step.' },
  { name: 'RES 3S', family: 'sdxl', kind: 'ODE', stepType: 'runge-kutta', vPredOk: true, callsPerStep: '3', schedules: SDXL_SIGMA, noteZh: '三階單步 RES（c=(0, 0.5, 1.0)），每步 3 次呼叫。', noteEn: '3-stage single-step RES (c=(0, 0.5, 1.0)); 3 calls per step.' },
  { name: 'UniPC', family: 'sdxl', kind: 'ODE', stepType: 'multi', vPredOk: true, callsPerStep: '1', schedules: SDXL_SIGMA, noteZh: '統一預測校正求解器，GPU 快取 sigma 減少同步。', noteEn: 'Unified predictor-corrector; caches sigmas on GPU for fewer syncs.' },
  { name: 'DDIM', family: 'sdxl', kind: 'ODE', stepType: 'single', vPredOk: true, callsPerStep: '1', schedules: SDXL_SPACING, noteZh: '經典確定性採樣器。', noteEn: 'Classic deterministic implicit solver.' },
  { name: 'DDPM', family: 'sdxl', kind: 'SDE', stepType: 'single', vPredOk: true, callsPerStep: '1', schedules: SDXL_SPACING, noteZh: '原始擴散隨機採樣器。', noteEn: 'Original stochastic denoising diffusion sampler.' },
  { name: 'PLMS', family: 'sdxl', kind: 'ODE', stepType: 'multi', vPredOk: false, callsPerStep: '1', schedules: SDXL_SPACING, noteZh: '偽線性多步（PNDM skip PRK）；不支援 v-prediction。', noteEn: 'Pseudo linear multistep (PNDM); no v-prediction.' },
  { name: 'LCM', family: 'sdxl', kind: 'SDE', stepType: 'distilled', vPredOk: true, callsPerStep: '1', schedules: SDXL_SPACING, noteZh: '專為 LCM 蒸餾模型與 LoRA 設計（低步數）。', noteEn: 'Designed for LCM distilled models/LoRAs (low steps).' },
  { name: 'TCD', family: 'sdxl', kind: 'SDE', stepType: 'distilled', vPredOk: true, callsPerStep: '1', schedules: SDXL_SPACING, noteZh: 'Trajectory Consistency Distillation 蒸餾採樣器。', noteEn: 'Trajectory Consistency Distillation sampler for few-step models.' },
];

const MOSS_NATIVE = new Set(['Euler', 'Euler a', 'Heun', 'DPM++ 2S', 'DEIS', 'ER SDE', 'RES 2S', 'RES 3S', 'LCM']);

export const FLOW_SAMPLERS: SamplerEntry[] = [
  { name: 'Euler', family: 'flow', kind: 'ODE', stepType: 'single', callsPerStep: '1', schedules: FLOW_SCHEDULES, noteZh: 'Anima Turbo、Krea 2、Z-Image、MOSS-Image 預設。', noteEn: 'Default for Anima Turbo, Krea 2, Z-Image, and MOSS-Image.' },
  { name: 'Euler a', family: 'flow', kind: 'SDE', stepType: 'single', callsPerStep: '1', schedules: FLOW_SCHEDULES, noteZh: 'Rectified Flow 祖先隨機版本。', noteEn: 'Ancestral stochastic Rectified Flow Euler.' },
  { name: 'Heun', family: 'flow', kind: 'ODE', stepType: 'runge-kutta', callsPerStep: '2', schedules: FLOW_SCHEDULES, noteZh: '對中間 sigma 重複取樣進行二階校正。', noteEn: '2nd-order FlowMatch Heun with doubled interior sigmas.' },
  { name: 'DPM++ 2S', family: 'flow', kind: 'ODE', stepType: 'runge-kutta', callsPerStep: '2', schedules: FLOW_SCHEDULES, noteZh: '單步二階 Flow DPM++。', noteEn: 'Single-step 2nd-order flow DPM++.' },
  { name: 'DPM++ 2M', family: 'flow', kind: 'ODE', stepType: 'multi', callsPerStep: '1', schedules: FLOW_SCHEDULES, noteZh: 'MOSS-Image 停用其 Automatic 排程避免末步過衝。', noteEn: 'Automatic grid disabled on MOSS-Image to prevent final-step overshoot.' },
  { name: 'DPM++ 2M SDE', family: 'flow', kind: 'SDE', stepType: 'multi', callsPerStep: '1', schedules: FLOW_SCHEDULES, noteZh: 'MOSS-Image 停用其 Automatic 排程。', noteEn: 'Automatic grid disabled on MOSS-Image.' },
  { name: 'DPM++ 2M SDE Heun', family: 'flow', kind: 'SDE', stepType: 'runge-kutta', callsPerStep: '2', schedules: FLOW_SCHEDULES, noteZh: 'MOSS-Image 停用其 Automatic 排程。', noteEn: 'Automatic grid disabled on MOSS-Image.' },
  { name: 'DPM++ 3M SDE', family: 'flow', kind: 'SDE', stepType: 'multi', callsPerStep: '1', schedules: FLOW_SCHEDULES, noteZh: '三階 Flow SDE，含 D2 修正；MOSS-Image 停用 Automatic。', noteEn: '3rd-order flow SDE with D2 fix; Automatic disabled on MOSS-Image.' },
  { name: 'DEIS', family: 'flow', kind: 'ODE', stepType: 'multi', callsPerStep: '1', schedules: FLOW_SCHEDULES, noteZh: 'log(sigma) 空間運作，terminal_sigma = 1e-4。', noteEn: 'Steps in log(sigma) with terminal_sigma = 1e-4.' },
  { name: 'SA-Solver', family: 'flow', kind: 'SDE', stepType: 'multi', callsPerStep: '1', schedules: FLOW_SCHEDULES, noteZh: 'terminal_sigma = 1e-4；MOSS-Image 停用 Automatic。', noteEn: 'Uses terminal_sigma = 1e-4; Automatic disabled on MOSS-Image.' },
  { name: 'ER SDE', family: 'flow', kind: 'SDE', stepType: 'multi', callsPerStep: '1', schedules: FLOW_SCHEDULES, noteZh: 'Anima (Standard) 預設；線條乾淨且隨機細節豐富。', noteEn: 'Default for Anima (Standard); clean lines and rich texture.' },
  { name: 'RES Multistep', family: 'flow', kind: 'ODE', stepType: 'multi', callsPerStep: '1', schedules: FLOW_SCHEDULES, noteZh: 'Anima 3.8B 預設（官方建議搭配 Beta 排程）。', noteEn: 'Default for Anima 3.8B (recommended with Beta schedule).' },
  { name: 'RES Multistep SDE', family: 'flow', kind: 'SDE', stepType: 'multi', callsPerStep: '1', schedules: FLOW_SCHEDULES, noteZh: 'VE 座標轉換後套用 η=1.0；MOSS-Image 停用 Automatic。', noteEn: 'VE-coordinate transform with η=1.0; Automatic disabled on MOSS-Image.' },
  { name: 'RES 3M', family: 'flow', kind: 'ODE', stepType: 'multi', callsPerStep: '1', schedules: FLOW_SCHEDULES, noteZh: '三階歷史 Flow RES；MOSS-Image 停用 Automatic。', noteEn: '3rd-order history Flow RES; Automatic disabled on MOSS-Image.' },
  { name: 'RES 2S', family: 'flow', kind: 'ODE', stepType: 'runge-kutta', callsPerStep: '2', schedules: FLOW_SCHEDULES, noteZh: '每步 2 次呼叫，末步直達 D(x)。', noteEn: '2 calls/step; jumps straight to D(x) on the final step.' },
  { name: 'RES 3S', family: 'flow', kind: 'ODE', stepType: 'runge-kutta', callsPerStep: '3', schedules: FLOW_SCHEDULES, noteZh: 'Kutta 節點 (0, 0.5, 1.0)，每步 3 次呼叫。', noteEn: 'Kutta nodes (0, 0.5, 1.0); 3 calls/step.' },
  { name: 'UniPC', family: 'flow', kind: 'ODE', stepType: 'multi', callsPerStep: '1', schedules: FLOW_SCHEDULES, noteZh: 'MOSS-Image 停用其 Automatic 排程。', noteEn: 'Automatic grid disabled on MOSS-Image.' },
  { name: 'LCM', family: 'flow', kind: 'SDE', stepType: 'distilled', callsPerStep: '1', schedules: FLOW_SCHEDULES, noteZh: '適用於 Flow 蒸餾模型低步數取樣。', noteEn: 'Intended for distilled flow models at low step counts.' },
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
  calibratable?: boolean;
  sdxlOnly?: boolean;
  basis: string;
  summaryZh: string;
  summaryEn: string;
  keepCount: string;
  params: string;
}

export const CACHE_METHODS: CacheMethodSpec[] = [
  {
    id: 'seacache',
    name: 'SeaCache',
    mode: 'feature',
    gateType: 'adaptive',
    basis: 'arXiv 2602.18993',
    summaryZh: '預設方法。使用 2D DCT-II 與 Wiener 濾波衡量 latent 變化，跨微調模型表現穩定。',
    summaryEn: 'UI default. Tracks Wiener-filtered 2D DCT-II latent change; generalizes well across finetunes.',
    keepCount: 'order + 1',
    params: 'threshold (0–2), beta (0–4, def 2), order (0–1, def 0)',
  },
  {
    id: 'easycache',
    name: 'EasyCache',
    mode: 'feature',
    gateType: 'adaptive',
    basis: 'H-EmbodVis/EasyCache',
    summaryZh: '依據最近兩次完整運算估計的 scale × |Δx| 決定是否跳步，並直接重用上次殘差。',
    summaryEn: 'Accumulates scale × mean(|Δx|) estimated from the last two full runs and reuses residuals.',
    keepCount: '1',
    params: 'threshold (0–1)',
  },
  {
    id: 'speckcast',
    name: 'SpecKCast',
    mode: 'output',
    gateType: 'adaptive',
    calibratable: true,
    basis: 'arXiv 2610.26837',
    summaryZh: '跳步完全不呼叫 denoiser！在 7 個 DCT 頻帶上以 Kalman 濾波器直接預測輸出。',
    summaryEn: 'Zero denoiser layers on skipped steps. Forecasts output via a 7-band DCT Kalman filter.',
    keepCount: 'Kalman state',
    params: 'threshold (0–2), max_skip (1–20, def 10), tau (0.01–1), temperature (0.5–5), risk_decay (0–2)',
  },
  {
    id: 'teacache',
    name: 'TeaCache',
    mode: 'feature',
    gateType: 'adaptive',
    calibratable: true,
    basis: 'arXiv 2411.19108',
    summaryZh: '以四次多項式對齊 timestep embedding 變化量累積誤差；支援單模型校準。',
    summaryEn: 'Uses a calibrated degree-4 polynomial of timestep-embedding change; supports per-model calibration.',
    keepCount: '1',
    params: 'threshold (0–2)',
  },
  {
    id: 'spectrum',
    name: 'Spectrum',
    mode: 'feature',
    gateType: 'growing',
    basis: 'hanjq17/Spectrum',
    summaryZh: '從 window 開始隨步數成長跳步間隔（+flex），結合頻譜脊迴歸與線性 Taylor 預測。',
    summaryEn: 'Growing skip interval starting at window (+flex), blending spectral ridge regression and linear Taylor.',
    keepCount: 'degree + 4',
    params: 'window (2–10, def 2), flex (0–5, def 0.75), degree (1–6, def 4), ridge (0.001–10), blend (0–1)',
  },
  {
    id: 'hicache',
    name: 'HiCache',
    mode: 'feature',
    gateType: 'interval',
    basis: 'arXiv 2508.16984',
    summaryZh: '固定 interval 跳步，使用 Hermite 多項式展開過去的特徵殘差。',
    summaryEn: 'Fixed interval skipping with Hermite polynomial expansion over cached residuals.',
    keepCount: 'order + 1',
    params: 'interval (2–10, def 3), order (1–3, def 2), sigma (0.1–1, def 0.5)',
  },
  {
    id: 'taylorseer',
    name: 'TaylorSeer',
    mode: 'feature',
    gateType: 'interval',
    basis: 'arXiv 2503.06923',
    summaryZh: '固定 interval 跳步，以有限差分 Taylor 展開外推後續特徵。',
    summaryEn: 'Fixed interval skipping using finite-difference Taylor extrapolation.',
    keepCount: 'order + 1',
    params: 'interval (2–10, def 3), order (1–3, def 1)',
  },
  {
    id: 'deepcache',
    name: 'DeepCache',
    mode: 'feature',
    gateType: 'interval',
    sdxlOnly: true,
    basis: 'horseee/DeepCache',
    summaryZh: 'SDXL / SDXL (Split) 限定。於 UNet 淺層分支掛鉤重用深層區塊輸出。',
    summaryEn: 'SDXL / SDXL (Split) only. Hooks shallow UNet branches to reuse deep-block features.',
    keepCount: '1 (branch=2 keeps 2)',
    params: 'interval (2–10, def 3), branch (0–2, def 0)',
  },
];

export interface CacheArchDefault {
  id: string;
  label: string;
  stepsDefault: number;
  warmup: number;
  tail: number;
  seacache: number;
  easycache: number;
  speckcast: number;
  teacache: number;
}

export const CACHE_ARCH_DEFAULTS: CacheArchDefault[] = [
  { id: 'sdxl', label: 'SDXL / SDXL (Split)', stepsDefault: 25, warmup: 6, tail: 1, seacache: 0.12, easycache: 0.12, speckcast: 0.15, teacache: 0.1 },
  { id: 'anima_std', label: 'Anima (Standard)', stepsDefault: 30, warmup: 6, tail: 1, seacache: 0.2, easycache: 0.08, speckcast: 0.12, teacache: 0.1 },
  { id: 'anima_turbo', label: 'Anima (Turbo)', stepsDefault: 8, warmup: 3, tail: 1, seacache: 0.3, easycache: 0.15, speckcast: 0.5, teacache: 0.1 },
  { id: 'anima_3_8b', label: 'Anima 3.8B', stepsDefault: 30, warmup: 6, tail: 1, seacache: 0.3, easycache: 0.3, speckcast: 0.6, teacache: 0.4 },
  { id: 'moss_image', label: 'MOSS-Image', stepsDefault: 50, warmup: 10, tail: 1, seacache: 0.12, easycache: 0.12, speckcast: 0.12, teacache: 0.15 },
  { id: 'krea2_raw', label: 'Krea 2 (Raw)', stepsDefault: 28, warmup: 6, tail: 1, seacache: 0.2, easycache: 0.12, speckcast: 0.15, teacache: 0.15 },
  { id: 'krea2_turbo', label: 'Krea 2 (Turbo)', stepsDefault: 8, warmup: 3, tail: 1, seacache: 0.3, easycache: 0.12, speckcast: 0.5, teacache: 0.15 },
  { id: 'z_image_base', label: 'Z-Image (Base)', stepsDefault: 28, warmup: 10, tail: 1, seacache: 0.2, easycache: 0.25, speckcast: 0.15, teacache: 0.15 },
  { id: 'z_image_turbo', label: 'Z-Image (Turbo)', stepsDefault: 8, warmup: 3, tail: 1, seacache: 0.3, easycache: 0.3, speckcast: 0.5, teacache: 0.35 },
];
