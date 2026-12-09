import { useVirtualizer } from '@tanstack/react-virtual'
import { useLayoutEffect, useRef, type HTMLAttributes, type ReactNode } from 'react'

interface VirtualThumbListProps<T> extends Omit<HTMLAttributes<HTMLDivElement>, 'children'> {
  items: T[]
  getKey: (item: T) => string
  children: (item: T) => ReactNode
  columns?: number
  horizontal?: boolean
  /** Gap between items and main-axis padding in px; set cross-axis padding with className. */
  gap: number
  padding: number
  estimateSize: number
  /** Scrolls this item to the center whenever it changes. */
  activeIndex?: number
}

/** Scroll container that only mounts the rows of thumbnails near its viewport. */
export function VirtualThumbList<T>({
  items,
  getKey,
  children,
  columns = 1,
  horizontal = false,
  gap,
  padding,
  estimateSize,
  activeIndex = -1,
  ...props
}: VirtualThumbListProps<T>) {
  const scrollRef = useRef<HTMLDivElement>(null)
  // oxlint-disable-next-line react/incompatible-library -- the build does not run React Compiler
  const virtualizer = useVirtualizer({
    count: Math.ceil(items.length / columns),
    getScrollElement: () => scrollRef.current,
    estimateSize: () => estimateSize,
    getItemKey: (row) => getKey(items[row * columns]),
    horizontal,
    gap,
    paddingStart: padding,
    paddingEnd: padding,
  })

  const scrolledRef = useRef(false)
  useLayoutEffect(() => {
    if (activeIndex < 0) return
    virtualizer.scrollToIndex(Math.floor(activeIndex / columns), {
      align: 'center',
      behavior: scrolledRef.current ? 'smooth' : 'auto',
    })
    // The virtualizer reads the new offset on the next scroll event, too late for a view transition snapshot.
    if (!scrolledRef.current) scrollRef.current?.dispatchEvent(new Event('scroll'))
    scrolledRef.current = true
  }, [activeIndex, columns, virtualizer])

  const rows = virtualizer.getVirtualItems()
  const total = virtualizer.getTotalSize()
  const offset = rows[0]?.start ?? 0
  return (
    <div ref={scrollRef} {...props}>
      <div style={horizontal ? { width: total } : { height: total }}>
        <div
          className={horizontal ? 'flex' : 'flex flex-col'}
          style={{ gap, transform: horizontal ? `translateX(${offset}px)` : `translateY(${offset}px)` }}
        >
          {rows.map((row) => (
            <div
              key={row.key}
              data-index={row.index}
              ref={virtualizer.measureElement}
              className={columns > 1 ? 'grid' : 'flex'}
              style={columns > 1 ? { gap, gridTemplateColumns: `repeat(${columns}, minmax(0, 1fr))` } : undefined}
            >
              {items.slice(row.index * columns, (row.index + 1) * columns).map((item) => children(item))}
            </div>
          ))}
        </div>
      </div>
    </div>
  )
}
