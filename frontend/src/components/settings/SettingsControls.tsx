import { ChevronDown } from 'lucide-react'
import { useContext, useId, useState, type ReactNode } from 'react'
import { useTranslation } from 'react-i18next'
import { ProfileFieldContext, useProfileFieldMode } from '@/components/settings/profileFieldContext'
import { Checkbox } from '@/components/ui/checkbox'
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from '@/components/ui/collapsible'
import { Label } from '@/components/ui/label'
import { NumberField } from '@/components/ui/number-field'
import {
  Select,
  SelectContent,
  SelectGroup,
  SelectItem,
  SelectLabel,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select'
import { Slider } from '@/components/ui/slider'
import { Switch } from '@/components/ui/switch'
import { FIELD_SPEC_BY_KEY, type ProfileFieldKey } from '@/lib/profiles'
import { cn, sliderFirst } from '@/lib/utils'

/** Transparent pass-through in the settings sidebar; wraps each field with an include checkbox in ProfileEditDialog. */
export function ProfileFieldSlot({
  field,
  inlineControl,
  children,
}: {
  field: ProfileFieldKey
  inlineControl?: ReactNode
  children?: ReactNode
}) {
  const { t } = useTranslation()
  const ctx = useContext(ProfileFieldContext)
  const checkboxId = useId()
  if (!ctx) return children ?? null
  if (!ctx.available.has(field)) return null
  const checked = ctx.included.has(field)
  const label = t(FIELD_SPEC_BY_KEY[field].labelKey)
  return (
    <div
      className={cn(
        'rounded-md border transition-colors',
        checked ? 'border-border/70 bg-card/80 shadow-2xs' : 'border-transparent',
      )}
    >
      <div className="flex items-center">
        <label
          htmlFor={checkboxId}
          className={cn(
            'flex min-w-0 flex-1 cursor-pointer items-center gap-2 rounded-md text-xs font-medium transition-colors',
            checked
              ? 'px-2.5 py-2 text-foreground'
              : 'px-2 py-1.5 text-muted-foreground hover:bg-muted/40 hover:text-foreground',
          )}
        >
          <Checkbox id={checkboxId} aria-label={label} checked={checked} onCheckedChange={() => ctx.onToggle(field)} />
          <span className="min-w-0 flex-1 truncate">{label}</span>
        </label>
        {checked && inlineControl && <div className="shrink-0 pr-2.5">{inlineControl}</div>}
      </div>
      {checked && !inlineControl && children && <div className="grid gap-2.5 pr-2.5 pb-2 pl-8.5">{children}</div>}
    </div>
  )
}

export function ProfileSwitchField({
  field,
  checked,
  disabled,
  onCheckedChange,
}: {
  field: ProfileFieldKey
  checked: boolean
  disabled?: boolean
  onCheckedChange: (checked: boolean) => void
}) {
  const { t } = useTranslation()
  return (
    <ProfileFieldSlot
      field={field}
      inlineControl={
        <div className="flex items-center gap-2">
          <span className="text-[11px] text-muted-foreground">{t(checked ? 'on' : 'off')}</span>
          <Switch
            aria-label={t(FIELD_SPEC_BY_KEY[field].labelKey)}
            checked={checked}
            disabled={disabled}
            onCheckedChange={onCheckedChange}
          />
        </div>
      }
    />
  )
}

export function GroupHeading({ children }: { children: ReactNode }) {
  return (
    <h2 className="-mb-2 border-t pt-4 text-[11px] font-semibold tracking-wider text-muted-foreground/80 uppercase first-of-type:border-t-0 first-of-type:pt-0">
      {children}
    </h2>
  )
}

export function NumberSetting({
  id,
  label,
  value,
  min,
  max,
  step,
  sliderMax = max,
  description,
  disabled = false,
  hideLabel = false,
  className,
  onChange,
}: {
  id: string
  label: string
  value: number
  min: number
  max: number
  step: number
  sliderMax?: number
  description?: string
  disabled?: boolean
  hideLabel?: boolean
  className?: string
  onChange: (v: number) => void
}) {
  const profileMode = useProfileFieldMode()
  return (
    <section className={cn('grid gap-1.5', className)}>
      {!hideLabel && (
        <Label htmlFor={id} className="text-xs text-muted-foreground">
          {label}
        </Label>
      )}
      <div className="flex items-center gap-2">
        <Slider
          aria-label={label}
          min={min}
          max={sliderMax}
          step={step}
          disabled={disabled}
          value={[Math.min(sliderMax, Math.max(min, value))]}
          onValueChange={(v) => onChange(sliderFirst(v))}
          className="mr-1 flex-1"
        />
        <NumberField
          id={id}
          aria-label={hideLabel ? label : undefined}
          min={min}
          max={max}
          step={step}
          value={value}
          disabled={disabled}
          onValueChange={(v) => v !== null && onChange(v)}
          onValueCommitted={(v) => v === null && onChange(min)}
          className="w-20 text-right tabular-nums desktop:w-16"
        />
      </div>
      {description && !profileMode && <p className="text-[11px] text-muted-foreground">{description}</p>}
    </section>
  )
}

export function SwitchSetting({
  id,
  label,
  checked,
  disabled,
  description,
  error,
  onCheckedChange,
}: {
  id: string
  label: string
  checked: boolean
  disabled: boolean
  description: ReactNode
  error?: string | null
  onCheckedChange: (checked: boolean) => void
}) {
  return (
    <section className="grid gap-1.5">
      <div className="flex items-center justify-between gap-2">
        <Label htmlFor={id} className="text-xs text-muted-foreground">
          {label}
        </Label>
        <Switch
          id={id}
          checked={checked}
          disabled={disabled}
          onCheckedChange={onCheckedChange}
        />
      </div>
      <p className="text-[11px] text-muted-foreground">{description}</p>
      {error && (
        <p role="alert" className="text-[11px] break-words text-destructive">
          {error}
        </p>
      )}
    </section>
  )
}

export function SelectSetting<T extends string>({
  id,
  label,
  value,
  items,
  disabled = false,
  description,
  error,
  hideLabel = false,
  className,
  onValueChange,
}: {
  id: string
  label: ReactNode
  value: T
  items: ReadonlyArray<{ value: T; label: string; group?: string }>
  disabled?: boolean
  description?: ReactNode
  error?: string | null
  hideLabel?: boolean
  className?: string
  onValueChange: (v: T) => void
}) {
  const profileMode = useProfileFieldMode()
  return (
    <section className={cn('grid gap-1.5', className)}>
      {!hideLabel && (
        <Label htmlFor={id} className="text-xs text-muted-foreground">
          {label}
        </Label>
      )}
      <Select
        value={value}
        items={items}
        disabled={disabled}
        onValueChange={(v) => {
          if (v) onValueChange(v as T)
        }}
      >
        <SelectTrigger
          id={id}
          aria-label={hideLabel && typeof label === 'string' ? label : undefined}
        >
          <SelectValue />
        </SelectTrigger>
        <SelectContent>
          {[...new Set(items.map((item) => item.group))].map((group) => (
            <SelectGroup key={group ?? ''}>
              {group && <SelectLabel>{group}</SelectLabel>}
              {items
                .filter((item) => item.group === group)
                .map((item) => (
                  <SelectItem key={item.value} value={item.value}>
                    {item.label}
                  </SelectItem>
                ))}
            </SelectGroup>
          ))}
        </SelectContent>
      </Select>
      {description && !profileMode && <p className="text-[11px] text-muted-foreground">{description}</p>}
      {error && (
        <p role="alert" className="text-[11px] break-words text-destructive">
          {error}
        </p>
      )}
    </section>
  )
}

export function AdvancedOptions({
  changed,
  forceOpen,
  children,
}: {
  changed: number
  forceOpen: boolean
  children: ReactNode
}) {
  const { t } = useTranslation()
  const [open, setOpen] = useState(false)
  if (forceOpen && !open) setOpen(true)
  return (
    <Collapsible
      open={open}
      onOpenChange={setOpen}
      className="rounded-lg border border-dashed px-3 py-2 data-open:pb-1"
    >
      <CollapsibleTrigger className="group/advanced flex w-full cursor-pointer items-center justify-between gap-2 rounded text-xs text-muted-foreground outline-none hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring">
        {t('advancedOptions')}
        <span className="flex items-center gap-1.5 text-[11px]">
          {changed > 0 && !open && t('nChanged', { n: changed })}
          <ChevronDown className="size-3.5 transition-transform group-data-panel-open/advanced:rotate-180" />
        </span>
      </CollapsibleTrigger>
      {/* -mx-2/px-2/pb-2 leave room for the highlight ring the overflow clip would cut off */}
      <CollapsibleContent className="-mx-2 h-(--collapsible-panel-height) overflow-hidden px-2 transition-[height] duration-200 data-ending-style:h-0 data-starting-style:h-0">
        <div className="grid gap-5 pt-3 pb-2">{children}</div>
      </CollapsibleContent>
    </Collapsible>
  )
}
