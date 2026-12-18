import { useEffect, useRef, useState } from 'react'

/** A value that clears itself `ms` after it was last shown. */
export function useTimedFlag<T>(ms: number): [T | null, (value: T) => void] {
  const [value, setValue] = useState<T | null>(null)
  const timerRef = useRef<number | null>(null)

  useEffect(
    () => () => {
      if (timerRef.current !== null) window.clearTimeout(timerRef.current)
    },
    [],
  )

  function show(next: T) {
    if (timerRef.current !== null) window.clearTimeout(timerRef.current)
    setValue(next)
    timerRef.current = window.setTimeout(() => {
      setValue(null)
      timerRef.current = null
    }, ms)
  }

  return [value, show]
}
