import { useState } from 'react';
import { ARCH_MEMORY_ROWS, type OffloadModeId } from '../../lib/siteData';
import type { Locale } from '../../lib/i18n';

interface Props {
  locale: Locale;
}

const MODE_META: Record<
  OffloadModeId,
  { zhLabel: string; enLabel: string; zhDesc: string; enDesc: string }
> = {
  off: {
    zhLabel: '關閉（全 GPU）',
    enLabel: 'Off (Full GPU)',
    zhDesc: '將整個模型保留在顯示卡記憶體（VRAM）中，完全不需搬移資料，速度最快。適合 VRAM 充裕的顯示卡，或記憶體與 CPU 共用的 APU / 內顯。',
    enDesc: 'Keeps the entire model in GPU VRAM without moving weights. Fastest when VRAM is sufficient, and recommended for APUs / integrated GPUs with shared memory.',
  },
  model: {
    zhLabel: '模型（預設）',
    enLabel: 'Model (Default)',
    zhDesc: '預設模式。一次只把目前階段需要的元件（文字編碼器、主模型或 VAE）放進 GPU，速度接近全 GPU，同時大幅節省 VRAM。',
    enDesc: 'Default mode. Loads one major component (text encoder, main model, or VAE) onto the GPU at a time, keeping speed close to Full GPU while using much less VRAM.',
  },
  streaming: {
    zhLabel: '串流',
    enLabel: 'Streaming',
    zhDesc: '運算目前這一層時，提前從系統記憶體非同步預取下一層，讓 6–8 GB VRAM 也能執行中大型模型，速度遠快於逐層模式。建議搭配 32 GB 以上 RAM。',
    enDesc: 'Prefetches the next layer asynchronously from system RAM while the current layer runs, fitting large models into 6–8 GB VRAM much faster than Sequential (32 GB+ RAM recommended).',
  },
  sequential: {
    zhLabel: '逐層',
    enLabel: 'Sequential',
    zhDesc: '一次只搬一層到 GPU，也不會把完整模型鎖在實體記憶體中。VRAM 用量最低、記憶體壓力最小，適合 4–6 GB VRAM 或 RAM 吃緊時跑大模型，但速度最慢。',
    enDesc: 'Loads one layer at a time without locking the full model in RAM. Lowest VRAM and memory-lock pressure. Best for 4–6 GB GPUs or limited RAM, though slowest.',
  },
};

const GPU_PRESETS = [8, 12, 16, 24, 32, 48];
const MAX_SCALE = 48;

export default function OffloadExplorer({ locale }: Props) {
  const zh = locale === 'zh-tw';
  const [mode, setMode] = useState<OffloadModeId>('model');
  const [gpuGb, setGpuGb] = useState<number>(16);

  return (
    <div className="not-prose my-8 rounded border border-[var(--rule)] bg-[var(--surface)] p-5 sm:p-6">
      <div className="flex flex-col gap-4 border-b border-[var(--rule)] pb-5 sm:flex-row sm:items-end sm:justify-between">
        <div className="space-y-2">
          <p className="font-mono text-[0.72rem] uppercase tracking-[0.1em] text-[var(--ink-muted)]">
            {zh ? 'VRAM 與 RAM 用量參考（1024×1024）' : 'VRAM & RAM estimates (1024×1024)'}
          </p>
          <div className="flex flex-wrap gap-1.5" role="group" aria-label={zh ? 'CPU Offload 模式' : 'CPU Offload mode'}>
            {(['off', 'model', 'streaming', 'sequential'] as OffloadModeId[]).map((m) => (
              <button
                key={m}
                type="button"
                onClick={() => setMode(m)}
                className={`cursor-pointer rounded-sm border px-3 py-1.5 text-xs font-mono transition-colors ${
                  mode === m
                    ? 'border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--ink)] font-semibold'
                    : 'border-[var(--rule)] text-[var(--ink-muted)] hover:text-[var(--ink)]'
                }`}
              >
                {zh ? MODE_META[m].zhLabel : MODE_META[m].enLabel}
              </button>
            ))}
          </div>
        </div>

        <div className="space-y-1.5 shrink-0">
          <p className="font-mono text-[0.7rem] uppercase tracking-[0.08em] text-[var(--ink-muted)]">
            {zh ? '你的 GPU VRAM' : 'Your GPU VRAM'}
          </p>
          <div className="flex flex-wrap gap-1">
            {GPU_PRESETS.map((gb) => (
              <button
                key={gb}
                type="button"
                onClick={() => setGpuGb(gb)}
                className={`cursor-pointer rounded-sm px-2 py-1 font-mono text-xs tabular-nums transition-colors ${
                  gpuGb === gb
                    ? 'bg-[var(--ink)] text-[var(--bg)] font-medium'
                    : 'bg-[var(--surface-subtle)] text-[var(--ink-muted)] hover:text-[var(--ink)]'
                }`}
              >
                {gb}G
              </button>
            ))}
          </div>
        </div>
      </div>

      <p className="mt-4 text-sm leading-relaxed text-[var(--ink-secondary)]">
        {zh ? MODE_META[mode].zhDesc : MODE_META[mode].enDesc}
      </p>

      <div className="mt-6 space-y-4">
        {ARCH_MEMORY_ROWS.map((row) => {
          const [minV, maxV] = row.vram[mode];
          const pctMax = Math.min(100, (maxV / MAX_SCALE) * 100);
          const pctMin = Math.min(100, (minV / MAX_SCALE) * 100);
          const markerPct = (gpuGb / MAX_SCALE) * 100;
          const status =
            maxV <= gpuGb
              ? 'ok'
              : minV <= gpuGb
                ? 'tight'
                : 'over';

          const barColor =
            status === 'ok'
              ? 'var(--ok)'
              : status === 'tight'
                ? 'var(--warn)'
                : 'var(--danger)';

          const statusLabel =
            status === 'ok'
              ? zh ? '充裕' : 'Fits'
              : status === 'tight'
                ? zh ? '接近上限' : 'Tight'
                : zh ? '超出 VRAM' : 'Over';

          return (
            <div key={row.id} className="grid gap-1.5 sm:grid-cols-[215px_1fr_118px] sm:items-center sm:gap-4">
              <div>
                <div className="text-sm font-medium text-[var(--ink)]">{row.label}</div>
                <div className="text-[0.72rem] text-[var(--ink-muted)]">
                  {zh ? row.noteZh : row.noteEn} · {zh ? `建議 RAM ${row.ramLabel}` : `Rec. RAM ${row.ramLabel}`}
                </div>
              </div>

              <div className="relative h-5 rounded-sm bg-[var(--chart-track)] overflow-hidden">
                {/* Base range bar */}
                <div
                  className="absolute inset-y-0 left-0 transition-all duration-300"
                  style={{ width: `${pctMax}%`, background: barColor, opacity: 0.24 }}
                />
                <div
                  className="absolute inset-y-0 left-0 transition-all duration-300"
                  style={{ width: `${pctMin}%`, background: barColor, opacity: 0.78 }}
                />
                {/* GPU capacity marker */}
                <div
                  className="absolute inset-y-0 w-0.5 bg-[var(--ink)]"
                  style={{ left: `${markerPct}%` }}
                  aria-hidden="true"
                />
              </div>

              <div className="flex items-center justify-between sm:justify-end gap-2 font-mono text-xs tabular-nums">
                <span className="text-[var(--ink)]">
                  {minV === maxV ? `${minV} GB` : `${minV}–${maxV} GB`}
                </span>
                <span
                  className="rounded-sm px-1.5 py-0.5 text-[0.68rem] font-medium"
                  style={{
                    color: barColor,
                    background:
                      status === 'ok'
                        ? 'var(--ok-soft)'
                        : status === 'tight'
                          ? 'var(--warn-soft)'
                          : 'var(--danger-soft)',
                  }}
                >
                  {statusLabel}
                </span>
              </div>
            </div>
          );
        })}
      </div>

      <div className="mt-5 flex flex-wrap items-center justify-between gap-2 border-t border-[var(--rule)] pt-3 text-xs text-[var(--ink-muted)]">
        <span>
          {zh
            ? `垂直標線代表 ${gpuGb} GB VRAM。以上為 1024×1024 單張生成的參考值，實際用量會依解析度、批次與量化格式變動。`
            : `Vertical line marks ${gpuGb} GB VRAM. Values are 1024×1024 single-image estimates; actual usage varies with resolution, batch size, and quantization.`}
        </span>
        <span className="font-mono">
          {mode === 'off'
            ? zh ? '未使用 Offload，只在載入模型時短暫佔用 RAM' : 'Offload off: RAM is only used while loading'
            : zh ? '維持 Offload 時會持續佔用系統 RAM（依模型約 16–64 GB 以上）' : 'System RAM stays in use while loaded (16–64 GB+ depending on model)'}
        </span>
      </div>
    </div>
  );
}
