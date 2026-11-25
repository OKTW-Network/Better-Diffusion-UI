export { cn } from 'cn'

export function clampDimension(n: number, multiple = 8): number {
  const clamped = Math.min(2048, Math.max(256, Number.isFinite(n) ? n : 1024))
  return Math.round(clamped / multiple) * multiple
}
