import { useState } from 'react';
import { ARCH_MEMORY_ROWS, type OffloadModeId } from '../../lib/siteData';
import type { Locale } from '../../lib/i18n';

interface Props {
  locale: Locale;
}

const MODE_META: Record<
  OffloadModeId,
  { label: string; zhDesc: string; enDesc: string }
> = {
  off: {
    label: 'Off (Full GPU)',
    zhDesc: '完整權重常駐 VRAM，完全沒有 CPU ↔ GPU 搬運延遲；SDXL 僅在此模式啟用 cross-attention K/V 預計算。',
    enDesc: 'Keeps every module resident in VRAM with zero transfer overhead. Only mode enabling SDXL cross-attention K/V cache.',
  },
  model: {
    label: 'Model (Default)',
    zhDesc: '預設模式。同時僅將目前階段的元件（例如 Text Encoder / DiT / VAE）放進 GPU，並保留原始 CPU 張量不重複複製回 RAM。',
    enDesc: 'Default. Moves one major component onto the GPU at a time and restores original CPU tensors instead of copying back.',
  },
  streaming: {
    label: 'Streaming',
    zhDesc: '將整個模型打包進多塊共享 pinned RAM 緩衝區（預設每塊 256 MiB，依剩餘量與單張量大小調整，張量以 512 bytes 對齊以減少 PyTorch 記憶體浪費），透過獨立 copy stream 非同步預取下一個區塊，顯存峰值壓至 2–3 塊。',
    enDesc: 'Packs the entire model into multiple shared pinned-RAM buffers (256 MiB by default, scaled to remaining or single-tensor size, 512-byte tensor alignment) and prefetches asynchronously on a side stream (2–3 blocks in VRAM).',
  },
  sequential: {
    label: 'Sequential',
    zhDesc: '不鎖定 pinned RAM，每塊／每層同步搬運後立即釋放；顯存與鎖定 RAM 需求最低，但速度最慢。',
    enDesc: 'Avoids pinning RAM and copies one block/leaf synchronously at a time. Lowest memory lock, slowest generation.',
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
            {zh ? '互動式記憶體預算對比（1024×1024）' : 'Interactive memory estimator (1024×1024)'}
          </p>
          <div className="flex flex-wrap gap-1.5" role="group" aria-label="CPU Offload mode">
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
                {MODE_META[m].label}
              </button>
            ))}
          </div>
        </div>

        <div className="space-y-1.5 shrink-0">
          <p className="font-mono text-[0.7rem] uppercase tracking-[0.08em] text-[var(--ink-muted)]">
            {zh ? '你的 GPU 顯存' : 'Your GPU VRAM'}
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
            <div key={row.id} className="grid gap-1.5 sm:grid-cols-[190px_1fr_118px] sm:items-center sm:gap-4">
              <div>
                <div className="text-sm font-medium text-[var(--ink)]">{row.label}</div>
                <div className="text-[0.72rem] text-[var(--ink-muted)]">
                  {zh ? row.noteZh : row.noteEn}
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
            ? `垂直黑線代表 ${gpuGb} GB VRAM。估算數據對應專案 README 與 1024×1024 單張基準，實際值隨解析度、batch 與量化格式變動。`
            : `Vertical line marks ${gpuGb} GB VRAM. Values reflect README 1024×1024 single-image estimates; actual usage varies with size, batch, and quantization.`}
        </span>
        <span className="font-mono">{mode === 'off' ? 'RAM: minimal' : 'RAM: 16–64 GB+'}</span>
      </div>
    </div>
  );
}
