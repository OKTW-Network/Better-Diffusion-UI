export { cn } from 'cn'

export const formatBytes = (n: number) =>
  n >= 2 ** 30 ? `${(n / 2 ** 30).toFixed(2)} GB` : `${(n / 2 ** 20).toFixed(0)} MB`

export const stripSafetensorsExt = (name: string) => name.replace(/\.safetensors$/i, '')

export const sliderFirst = (v: number | readonly number[]) => (typeof v === 'number' ? v : v[0])

export type HighlightTarget = string | ReadonlySet<string> | null

export const isFieldHighlighted = (highlighted: HighlightTarget, ...fields: string[]): boolean => {
  if (!highlighted) return false
  if (typeof highlighted === 'string') return highlighted === 'all' || fields.includes(highlighted)
  return fields.some((f) => highlighted.has(f))
}

export const highlightClass = (highlightedField: HighlightTarget, ...fields: string[]) =>
  isFieldHighlighted(highlightedField, ...fields)
    ? 'ring-2 ring-primary/70 rounded-lg p-1.5 -m-1.5 transition-shadow'
    : 'transition-shadow'
