import { useReducer } from "react"
import { NumberField as NumberFieldPrimitive } from "@base-ui/react/number-field"
import { cn } from "cn"

function NumberField({
  className,
  placeholder,
  step = 1,
  format,
  onValueCommitted,
  ...props
}: Omit<NumberFieldPrimitive.Root.Props, "step"> & {
  step?: number
  placeholder?: string
}) {
  const [syncKey, resync] = useReducer((n: number) => n + 1, 0)
  const decimals = String(step).split(".")[1]?.length ?? 0
  return (
    <NumberFieldPrimitive.Root
      key={syncKey}
      data-slot="number-field"
      step={step}
      format={
        format ?? {
          useGrouping: false,
          minimumFractionDigits: decimals,
          maximumFractionDigits: decimals ? Math.max(decimals, 4) : 0,
        }
      }
      onValueCommitted={(value, details) => {
        onValueCommitted?.(value, details)
        // Base UI keeps the typed text when the parent normalizes to an unchanged value, so remount on blur;
        // skip when the window lost focus (activeElement stays on the input) so focus returns on switch back
        if (
          (details.reason === "input-blur" || details.reason === "input-clear") &&
          document.activeElement !== details.event.target
        )
          resync()
      }}
      {...props}
    >
      <NumberFieldPrimitive.Input
        placeholder={placeholder}
        onKeyDown={(e) => {
          if (e.key === "Enter") e.currentTarget.blur()
        }}
        className={cn(
          "h-9 w-full min-w-0 rounded-lg border border-input bg-transparent px-2.5 py-1 text-base transition-colors outline-none placeholder:text-muted-foreground focus-visible:border-ring focus-visible:ring-3 focus-visible:ring-ring/50 disabled:pointer-events-none disabled:cursor-not-allowed disabled:bg-input/50 disabled:opacity-50 desktop:h-8 desktop:text-sm dark:bg-input/30 dark:disabled:bg-input/80",
          className
        )}
      />
    </NumberFieldPrimitive.Root>
  )
}

export { NumberField }
