import { useMemo, useState } from 'react';
import { FLOW_SAMPLERS, MOSS_AUTOMATIC_DISABLED, SDXL_SAMPLERS } from '../../lib/siteData';
import type { Locale } from '../../lib/i18n';

interface Props {
  locale: Locale;
}

export default function SamplerExplorer({ locale }: Props) {
  const zh = locale === 'zh-tw';
  const [family, setFamily] = useState<'sdxl' | 'flow'>('sdxl');
  const [kindFilter, setKindFilter] = useState<'ALL' | 'ODE' | 'SDE'>('ALL');
  const [onlyVPred, setOnlyVPred] = useState(false);
  const [onlyMossAuto, setOnlyMossAuto] = useState(false);
  const [query, setQuery] = useState('');

  const mossDisabledSet = useMemo(() => new Set(MOSS_AUTOMATIC_DISABLED), []);

  const rows = useMemo(() => {
    const source = family === 'sdxl' ? SDXL_SAMPLERS : FLOW_SAMPLERS;
    return source.filter((s) => {
      if (kindFilter !== 'ALL' && s.kind !== kindFilter) return false;
      if (family === 'sdxl' && onlyVPred && !s.vPredOk) return false;
      if (family === 'flow' && onlyMossAuto && mossDisabledSet.has(s.name)) return false;
      if (query.trim()) {
        const q = query.trim().toLowerCase();
        const text = `${s.name} ${s.noteZh} ${s.noteEn} ${s.schedules.join(' ')}`.toLowerCase();
        if (!text.includes(q)) return false;
      }
      return true;
    });
  }, [family, kindFilter, onlyVPred, onlyMossAuto, query, mossDisabledSet]);

  return (
    <div className="not-prose my-8 rounded border border-[var(--rule)] bg-[var(--surface)] p-5 sm:p-6">
      {/* Header & family switch */}
      <div className="flex flex-col gap-3 border-b border-[var(--rule)] pb-4 sm:flex-row sm:items-center sm:justify-between">
        <div className="flex gap-1.5" role="tablist">
          <button
            type="button"
            role="tab"
            aria-selected={family === 'sdxl'}
            onClick={() => setFamily('sdxl')}
            className={`cursor-pointer rounded-sm border px-3 py-1.5 font-mono text-xs transition-colors ${
              family === 'sdxl'
                ? 'border-[var(--ink)] bg-[var(--ink)] text-[var(--bg)] font-medium'
                : 'border-[var(--rule)] text-[var(--ink-muted)] hover:text-[var(--ink)]'
            }`}
          >
            SDXL ({SDXL_SAMPLERS.length})
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={family === 'flow'}
            onClick={() => setFamily('flow')}
            className={`cursor-pointer rounded-sm border px-3 py-1.5 font-mono text-xs transition-colors ${
              family === 'flow'
                ? 'border-[var(--ink)] bg-[var(--ink)] text-[var(--bg)] font-medium'
                : 'border-[var(--rule)] text-[var(--ink-muted)] hover:text-[var(--ink)]'
            }`}
          >
            Flow-Matching ({FLOW_SAMPLERS.length})
          </button>
        </div>

        <input
          type="search"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder={zh ? '搜尋取樣器或排程…' : 'Search sampler or schedule…'}
          className="w-full sm:w-56 rounded-sm border border-[var(--rule-strong)] bg-[var(--bg-elevated)] px-3 py-1.5 text-sm text-[var(--ink)] placeholder:text-[var(--ink-muted)]"
        />
      </div>

      {/* Filters */}
      <div className="mt-4 flex flex-wrap items-center gap-x-5 gap-y-2 text-xs">
        <div className="flex items-center gap-1.5">
          {(['ALL', 'ODE', 'SDE'] as const).map((k) => (
            <button
              key={k}
              type="button"
              onClick={() => setKindFilter(k)}
              className={`cursor-pointer rounded-sm px-2.5 py-1 font-mono transition-colors ${
                kindFilter === k
                  ? 'bg-[var(--accent-soft)] text-[var(--accent)] font-semibold border border-[var(--accent)]/40'
                  : 'bg-[var(--surface-subtle)] text-[var(--ink-muted)] hover:text-[var(--ink)] border border-transparent'
              }`}
            >
              {k === 'ALL' && zh ? '全部' : k}
            </button>
          ))}
        </div>

        {family === 'sdxl' && (
          <label className="inline-flex cursor-pointer items-center gap-2 text-[var(--ink-secondary)]">
            <input
              type="checkbox"
              checked={onlyVPred}
              onChange={(e) => setOnlyVPred(e.target.checked)}
              className="accent-[var(--accent)]"
            />
            <span>{zh ? '僅顯示支援 v-prediction' : 'v-prediction compatible only'}</span>
          </label>
        )}

        {family === 'flow' && (
          <label className="inline-flex cursor-pointer items-center gap-2 text-[var(--ink-secondary)]">
            <input
              type="checkbox"
              checked={onlyMossAuto}
              onChange={(e) => setOnlyMossAuto(e.target.checked)}
              className="accent-[var(--accent)]"
            />
            <span>{zh ? '僅顯示支援 MOSS Automatic 排程' : 'MOSS Automatic enabled only'}</span>
          </label>
        )}

        <span className="ml-auto font-mono text-[var(--ink-muted)] tabular-nums">
          {rows.length} / {family === 'sdxl' ? SDXL_SAMPLERS.length : FLOW_SAMPLERS.length}
        </span>
      </div>

      {/* Table */}
      <div className="mt-4 overflow-x-auto border-t border-[var(--rule-strong)]">
        <table className="w-full min-w-[620px] border-collapse text-sm">
          <thead>
            <tr className="border-b border-[var(--rule)] text-left font-mono text-[0.7rem] uppercase tracking-[0.07em] text-[var(--ink-muted)]">
              <th className="py-2.5 pr-4">{zh ? '取樣器' : 'Sampler'}</th>
              <th className="py-2.5 pr-4">{zh ? '類型' : 'Type'}</th>
              <th className="py-2.5 pr-4">{zh ? '每步運算' : 'Cost/step'}</th>
              <th className="py-2.5 pr-4">
                {family === 'sdxl' ? 'v-pred' : 'MOSS Auto'}
              </th>
              <th className="py-2.5 pr-4">
                {family === 'sdxl'
                  ? zh ? '支援排程（首項預設）' : 'Schedules (1st = default)'
                  : zh ? '支援排程' : 'Schedules'}
              </th>
              <th className="py-2.5">{zh ? '備註' : 'Notes'}</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((s) => {
              const mossAutoOk = !mossDisabledSet.has(s.name);
              const scheduleText =
                family === 'flow' && mossAutoOk
                  ? `Automatic (MOSS), ${s.schedules.join(', ')}`
                  : s.schedules.join(', ');
              return (
                <tr key={s.name} className="border-b border-[var(--rule)] last:border-0 align-top">
                  <td className="py-3 pr-4 font-mono text-[0.82rem] font-medium text-[var(--ink)] whitespace-nowrap">
                    {s.name}
                  </td>
                  <td className="py-3 pr-4">
                    <span
                      className={`inline-block rounded-sm px-1.5 py-0.5 font-mono text-[0.68rem] font-medium ${
                        s.kind === 'SDE'
                          ? 'bg-[var(--warn-soft)] text-[var(--warn)]'
                          : 'bg-[var(--surface-subtle)] text-[var(--ink-secondary)]'
                      }`}
                    >
                      {s.kind}
                    </span>
                  </td>
                  <td className="py-3 pr-4 font-mono text-xs tabular-nums text-[var(--ink-secondary)]">
                    {s.callsPerStep}×
                  </td>
                  <td className="py-3 pr-4 font-mono text-xs">
                    {family === 'sdxl' ? (
                      <span className={s.vPredOk ? 'text-[var(--ok)]' : 'text-[var(--ink-muted)]'}>
                        {s.vPredOk ? '✓' : '—'}
                      </span>
                    ) : (
                      <span className={mossAutoOk ? 'text-[var(--ok)]' : 'text-[var(--ink-muted)]'}>
                        {mossAutoOk ? '✓' : '—'}
                      </span>
                    )}
                  </td>
                  <td className="py-3 pr-4 text-xs text-[var(--ink-muted)]">
                    {scheduleText}
                  </td>
                  <td className="py-3 text-xs leading-relaxed text-[var(--ink-secondary)]">
                    {zh ? s.noteZh : s.noteEn}
                  </td>
                </tr>
              );
            })}
            {rows.length === 0 && (
              <tr>
                <td colSpan={6} className="py-8 text-center text-sm text-[var(--ink-muted)]">
                  {zh ? '沒有符合條件的取樣器。' : 'No samplers match your filters.'}
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>

      {family === 'flow' && (
        <p className="mt-3 border-t border-[var(--rule)] pt-3 text-xs text-[var(--ink-muted)]">
          {zh
            ? 'Flow 模型的預設排程依架構而定：Anima、Krea 2、Z-Image 預設為 Simple，Anima 3.8B 預設為 Beta。MOSS-Image 中標記 ✓ 的取樣器預設為 Automatic，其餘則預設為 Simple。'
            : 'Default Flow schedule depends on architecture: Simple for Anima / Krea 2 / Z-Image, Beta for Anima 3.8B, and Automatic (where marked ✓) or Simple for MOSS-Image.'}
        </p>
      )}
    </div>
  );
}
