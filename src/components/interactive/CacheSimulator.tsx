import { useEffect, useMemo, useState } from 'react';
import { Play, RotateCcw } from 'lucide-react';
import { CACHE_ARCH_DEFAULTS, CACHE_METHODS, type CacheMethodId } from '../../lib/siteData';
import type { Locale } from '../../lib/i18n';

interface Props {
  locale: Locale;
}

type StepKind = 'warmup' | 'full' | 'skip' | 'tail';

function simulateSchedule(
  steps: number,
  warmup: number,
  tail: number,
  method: CacheMethodId,
  interval: number,
  flex: number,
): StepKind[] {
  const result: StepKind[] = [];
  const safeWarmup = Math.min(warmup, steps);
  const safeTail = Math.min(tail, Math.max(0, steps - safeWarmup));
  const tailStart = steps - safeTail;

  let sinceFull = 0;
  let curWindow = interval;

  for (let i = 0; i < steps; i++) {
    if (i < safeWarmup) {
      result.push('warmup');
      sinceFull = 0;
      continue;
    }
    if (i >= tailStart) {
      result.push('tail');
      sinceFull = 0;
      continue;
    }

    if (method === 'hicache' || method === 'taylorseer' || method === 'deepcache') {
      if (sinceFull >= interval - 1) {
        result.push('full');
        sinceFull = 0;
      } else {
        result.push('skip');
        sinceFull += 1;
      }
    } else if (method === 'spectrum') {
      if (sinceFull >= Math.max(1, Math.floor(curWindow) - 1)) {
        result.push('full');
        sinceFull = 0;
        curWindow += flex;
      } else {
        result.push('skip');
        sinceFull += 1;
      }
    } else {
      // Adaptive illustrative cadence (higher density near middle, occasional refresh)
      const stride = method === 'speckcast' ? Math.max(2, interval + 1) : Math.max(2, interval);
      if (sinceFull >= stride - 1) {
        result.push('full');
        sinceFull = 0;
      } else {
        result.push('skip');
        sinceFull += 1;
      }
    }
  }
  return result;
}

export default function CacheSimulator({ locale }: Props) {
  const zh = locale === 'zh-tw';
  const [archId, setArchId] = useState('anima_std');
  const [method, setMethod] = useState<CacheMethodId>('seacache');
  const [steps, setSteps] = useState(30);
  const [warmup, setWarmup] = useState(6);
  const [tail, setTail] = useState(1);
  const [interval, setIntervalVal] = useState(3);
  const [cursor, setCursor] = useState<number | null>(null);

  const methodSpec = CACHE_METHODS.find((m) => m.id === method)!;

  const applyArch = (id: string) => {
    setArchId(id);
    const preset = CACHE_ARCH_DEFAULTS.find((a) => a.id === id);
    if (preset) {
      setSteps(preset.stepsDefault);
      setWarmup(preset.warmup);
      setTail(preset.tail);
      setCursor(null);
    }
  };

  const handleMethodChange = (next: CacheMethodId) => {
    setMethod(next);
    if (next === 'spectrum') {
      setIntervalVal(2);
    } else if (next === 'hicache' || next === 'taylorseer' || next === 'deepcache') {
      setIntervalVal(3);
    }
    setCursor(null);
  };

  const timeline = useMemo(
    () => simulateSchedule(steps, warmup, tail, method, interval, 0.75),
    [steps, warmup, tail, method, interval],
  );

  const fullCount = timeline.filter((s) => s !== 'skip').length;
  const skipCount = timeline.length - fullCount;
  const savePct = steps > 0 ? Math.round((skipCount / steps) * 100) : 0;

  useEffect(() => {
    if (cursor === null) return;
    if (cursor >= steps) {
      const stop = setTimeout(() => setCursor(null), 500);
      return () => clearTimeout(stop);
    }
    const timer = setTimeout(() => setCursor((c) => (c === null ? null : c + 1)), 110);
    return () => clearTimeout(timer);
  }, [cursor, steps]);

  const isAdaptive = methodSpec.gateType === 'adaptive';

  return (
    <div className="not-prose my-8 rounded border border-[var(--rule)] bg-[var(--surface)] p-5 sm:p-6">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--rule)] pb-4">
        <div>
          <p className="font-mono text-[0.72rem] uppercase tracking-[0.1em] text-[var(--ink-muted)]">
            {zh ? '快取跳步模擬' : 'Step-skipping simulator'}
          </p>
          <p className="mt-1 text-sm text-[var(--ink-secondary)]">
            {zh ? methodSpec.summaryZh : methodSpec.summaryEn}
          </p>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          <button
            type="button"
            onClick={() => setCursor(0)}
            className="inline-flex cursor-pointer items-center gap-1.5 rounded-sm bg-[var(--ink)] px-3 py-1.5 text-xs font-medium text-[var(--bg)] hover:opacity-90"
          >
            <Play className="size-3.5" />
            {zh ? '播放模擬' : 'Play'}
          </button>
          <button
            type="button"
            onClick={() => setCursor(null)}
            aria-label={zh ? '重設模擬' : 'Reset simulation'}
            className="inline-flex cursor-pointer items-center justify-center rounded-sm border border-[var(--rule)] p-1.5 text-[var(--ink-muted)] hover:text-[var(--ink)]"
          >
            <RotateCcw className="size-3.5" />
          </button>
        </div>
      </div>

      {/* Controls */}
      <div className="mt-5 grid gap-4 sm:grid-cols-2 lg:grid-cols-4 text-xs">
        <label className="space-y-1.5">
          <span className="font-mono uppercase tracking-[0.08em] text-[var(--ink-muted)]">
            {zh ? '快取方法' : 'Cache Method'}
          </span>
          <select
            value={method}
            onChange={(e) => handleMethodChange(e.target.value as CacheMethodId)}
            className="w-full rounded-sm border border-[var(--rule-strong)] bg-[var(--bg-elevated)] px-2.5 py-1.5 text-sm text-[var(--ink)]"
          >
            {CACHE_METHODS.map((m) => (
              <option key={m.id} value={m.id}>
                {m.name}{m.sdxlOnly ? ' (SDXL)' : ''}
              </option>
            ))}
          </select>
        </label>

        <label className="space-y-1.5">
          <span className="font-mono uppercase tracking-[0.08em] text-[var(--ink-muted)]">
            {zh ? '套用模型預設' : 'Model preset'}
          </span>
          <select
            value={archId}
            onChange={(e) => applyArch(e.target.value)}
            className="w-full rounded-sm border border-[var(--rule-strong)] bg-[var(--bg-elevated)] px-2.5 py-1.5 text-sm text-[var(--ink)]"
          >
            {CACHE_ARCH_DEFAULTS.map((a) => (
              <option key={a.id} value={a.id}>{a.label}</option>
            ))}
          </select>
        </label>

        <label className="space-y-1.5">
          <div className="flex justify-between font-mono text-[var(--ink-muted)]">
            <span>{zh ? '步數' : 'STEPS'}</span>
            <span className="text-[var(--ink)] tabular-nums">{steps}</span>
          </div>
          <input
            type="range"
            min={8}
            max={60}
            value={steps}
            onChange={(e) => { setSteps(Number(e.target.value)); setCursor(null); }}
            className="w-full accent-[var(--accent)]"
          />
        </label>

        <label className="space-y-1.5">
          <div className="flex justify-between font-mono text-[var(--ink-muted)]">
            <span>
              {isAdaptive
                ? zh ? '約略間隔' : 'APPROX. INTERVAL'
                : method === 'spectrum'
                  ? zh ? '起始間隔步數' : 'INITIAL INTERVAL'
                  : zh ? '間隔步數' : 'INTERVAL'}
            </span>
            <span className="text-[var(--ink)] tabular-nums">{interval}</span>
          </div>
          <input
            type="range"
            min={2}
            max={6}
            value={interval}
            onChange={(e) => { setIntervalVal(Number(e.target.value)); setCursor(null); }}
            className="w-full accent-[var(--accent)]"
          />
        </label>
      </div>

      {/* Step grid */}
      <div className="mt-6">
        <div className="flex flex-wrap gap-1.5">
          {timeline.map((kind, i) => {
            const isPastOrCurrent = cursor === null || i <= cursor;
            const isCurrent = cursor === i;
            const stepLabel = zh
              ? { warmup: '開頭完整步數', full: '完整計算', skip: '跳過', tail: '結尾完整步數' }[kind]
              : kind;
            const styleClass =
              kind === 'warmup'
                ? 'bg-[var(--ink)] text-[var(--bg)]'
                : kind === 'tail'
                  ? 'bg-[var(--ink-secondary)] text-[var(--bg)]'
                  : kind === 'full'
                    ? 'border border-[var(--ink)] bg-[var(--surface)] text-[var(--ink)]'
                    : methodSpec.mode === 'output'
                      ? 'border border-dashed border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)]'
                      : 'bg-[var(--accent-soft)] text-[var(--accent)] border border-[var(--accent)]/40';

            return (
              <div
                key={i}
                title={zh ? `第 ${i + 1} 步：${stepLabel}` : `Step ${i + 1}: ${stepLabel}`}
                className={`flex h-9 w-9 items-center justify-center rounded-sm font-mono text-[0.72rem] tabular-nums transition-opacity duration-150 ${styleClass} ${
                  isCurrent ? 'ring-2 ring-[var(--accent)] step-active' : ''
                } ${isPastOrCurrent ? 'opacity-100' : 'opacity-25'}`}
              >
                {i + 1}
              </div>
            );
          })}
        </div>

        {/* Summary & Legend */}
        <div className="mt-5 flex flex-wrap items-center justify-between gap-4 border-t border-[var(--rule)] pt-4 text-xs">
          <div className="flex flex-wrap gap-x-4 gap-y-2 text-[var(--ink-muted)]">
            <span className="inline-flex items-center gap-1.5">
              <span className="size-2.5 rounded-xs bg-[var(--ink)] inline-block" />
              {zh ? `開頭完整步數（${Math.min(warmup, steps)}）` : `Full at start (${Math.min(warmup, steps)})`}
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="size-2.5 rounded-xs border border-[var(--ink)] bg-[var(--surface)] inline-block" />
              {zh ? '完整計算' : 'Full run'}
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="size-2.5 rounded-xs bg-[var(--accent-soft)] border border-[var(--accent)]/50 inline-block" />
              {methodSpec.mode === 'output'
                ? zh ? '跳過（直接預測輸出）' : 'Skipped (forecast output)'
                : zh ? '跳過（預測）' : 'Skipped'}
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="size-2.5 rounded-xs bg-[var(--ink-secondary)] inline-block" />
              {zh ? `結尾完整步數（${Math.min(tail, Math.max(0, steps - warmup))}）` : `Full at end (${Math.min(tail, Math.max(0, steps - warmup))})`}
            </span>
          </div>
          <div className="font-mono text-sm tabular-nums text-[var(--ink)]">
            <span className="text-[var(--ink-muted)]">{zh ? '完整計算：' : 'Full: '}</span>
            <strong>{fullCount}</strong>
            <span className="mx-2 text-[var(--rule-strong)]">|</span>
            <span className="text-[var(--ink-muted)]">{zh ? '跳過比例：' : 'Skipped: '}</span>
            <strong className="text-[var(--accent)]">{zh ? `${skipCount}（${savePct}%）` : `${skipCount} (${savePct}%)`}</strong>
          </div>
        </div>
      </div>

      <p className="mt-2.5 text-[0.75rem] text-[var(--ink-muted)]">
        {isAdaptive
          ? zh
            ? `註：${methodSpec.name} 實際生成時會依畫面變化程度自動判斷何時完整計算，並非固定間隔。`
            : `Note: In practice, ${methodSpec.name} triggers full runs dynamically based on how much the image changes, not on a fixed interval.`
          : zh
            ? `註：${methodSpec.name} 會依照上述步數規則決定完整計算與跳過的步驟。`
            : `Note: ${methodSpec.name} follows the step cadence shown above.`}
      </p>
    </div>
  );
}
