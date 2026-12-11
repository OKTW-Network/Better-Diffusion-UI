import { Boxes, EyeOff } from 'lucide-react'
import { useEffect, useRef, useState, type MouseEvent, type PointerEvent } from 'react'
import { cn } from '@/lib/utils'

const LONG_PRESS_MS = 400
const isMouse = (e: PointerEvent) => e.pointerType === 'mouse'

/** Model cover; NSFW covers stay blurred unless a mouse hovers them or a finger long-presses them.
 * Driven by pointer type instead of CSS :hover, which touch screens emulate on tap and leave stuck. */
export function CoverImage({
  src,
  nsfw,
  alt,
  className,
}: {
  src: string | null
  nsfw: boolean
  alt: string
  className?: string
}) {
  const [failedSrc, setFailedSrc] = useState<string | null>(null)
  const [peeking, setPeeking] = useState(false)
  const timer = useRef<number | undefined>(undefined)
  const longPressed = useRef(false)
  useEffect(() => () => window.clearTimeout(timer.current), [])

  if (!src || src === failedSrc) {
    return (
      <div className={cn('flex items-center justify-center bg-muted text-muted-foreground', className)}>
        <Boxes className="size-1/3 max-h-8 max-w-8" aria-hidden="true" />
      </div>
    )
  }

  const press = nsfw && {
    onPointerEnter: (e: PointerEvent) => isMouse(e) && setPeeking(true),
    onPointerLeave: (e: PointerEvent) => isMouse(e) && setPeeking(false),
    onPointerDown: (e: PointerEvent) => {
      longPressed.current = false
      window.clearTimeout(timer.current) // a second finger must not leave the first one's timer running
      if (isMouse(e)) return
      timer.current = window.setTimeout(() => {
        longPressed.current = true
        setPeeking(true)
      }, LONG_PRESS_MS)
    },
    onPointerUp: (e: PointerEvent) => {
      if (isMouse(e)) return
      window.clearTimeout(timer.current)
      setPeeking(false)
    },
    onPointerCancel: () => {
      window.clearTimeout(timer.current)
      // the system took over a long press (image menu, callout): stay revealed until the next touch anywhere
      if (longPressed.current) {
        document.addEventListener('pointerdown', () => setPeeking(false), { once: true, capture: true })
      }
    },
    // a long press must not also open the card it sits in
    onClickCapture: (e: MouseEvent) => {
      if (!longPressed.current) return
      longPressed.current = false
      e.preventDefault()
      e.stopPropagation()
    },
  }
  const blurred = nsfw && !peeking

  return (
    <div {...press} className={cn('relative overflow-hidden bg-muted', className)}>
      <img
        src={src}
        alt={alt}
        loading="lazy"
        decoding="async"
        onError={() => setFailedSrc(src)}
        className={cn(
          'size-full object-cover',
          nsfw && 'transition-[filter,scale]',
          blurred && 'scale-110 blur-xl',
        )}
      />
      {blurred && (
        <span className="pointer-events-none absolute inset-0 flex items-center justify-center text-white/90">
          <EyeOff className="size-4 drop-shadow" aria-hidden="true" />
        </span>
      )}
    </div>
  )
}
