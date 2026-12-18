export { cn } from 'cn'

export const formatBytes = (n: number) =>
  n >= 2 ** 30 ? `${(n / 2 ** 30).toFixed(2)} GB` : `${(n / 2 ** 20).toFixed(0)} MB`

export const stripSafetensorsExt = (name: string) => name.replace(/\.safetensors$/i, '')

export const sliderFirst = (v: number | readonly number[]) => (typeof v === 'number' ? v : v[0])

export const highlightClass = (highlightedField: string | null, field: string) =>
  highlightedField === field || highlightedField === 'all'
    ? 'ring-2 ring-primary/70 rounded-lg p-1.5 -m-1.5 transition-shadow'
    : 'transition-shadow'
