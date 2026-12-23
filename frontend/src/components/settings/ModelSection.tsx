import { RefreshCw, X } from 'lucide-react'
import { useId } from 'react'
import { useTranslation } from 'react-i18next'
import type { ArchitectureInfo, LoraRef, ModelsCatalog, SamplingOptions } from '@/api/client'
import {
  AdvancedOptions,
  GroupHeading,
  NumberSetting,
  SelectSetting,
} from '@/components/settings/SettingsControls'
import { Button } from '@/components/ui/button'
import {
  Combobox,
  ComboboxCollection,
  ComboboxContent,
  ComboboxEmpty,
  ComboboxGroup,
  ComboboxGroupLabel,
  ComboboxInput,
  ComboboxItem,
  ComboboxList,
  ComboboxTrigger,
} from '@/components/ui/combobox'
import { Label } from '@/components/ui/label'
import { NumberField } from '@/components/ui/number-field'
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select'
import { Slider } from '@/components/ui/slider'
import { countChangedOptions, type GenerationSettings } from '@/lib/generation'
import { cn, highlightClass, sliderFirst, stripSafetensorsExt } from '@/lib/utils'

const MODEL_ADVANCED_KEYS = ['clip_skip', 'prediction'] as const

type SlotGroup = { label: string | null; items: string[] }

function matchesSearch(item: string, query: string) {
  const terms = query.trim().toLowerCase().split(/\s+/).filter(Boolean)
  const hay = item.toLowerCase()
  return terms.every((term) => hay.includes(term))
}

function LoraList({
  id,
  loras,
  files,
  onChange,
}: {
  id: string
  loras: LoraRef[]
  files: string[]
  onChange: (next: LoraRef[]) => void
}) {
  const { t } = useTranslation()
  const activeLoraFiles = new Set(loras.map((l) => l.file))
  const fileSet = new Set(files)
  const addable = files.filter((f) => !activeLoraFiles.has(f))
  const update = (i: number, weight: number) =>
    onChange(loras.map((l, j) => (j === i ? { ...l, weight } : l)))

  return (
    <div className="grid min-w-0 grid-cols-1 gap-1.5">
      <Label htmlFor={`${id}-lora-add`} className="block text-xs text-muted-foreground">
        LoRA<span className="opacity-70">{t('optional')}</span>
      </Label>
      {loras.map((lora, i) => {
        const hasFile = fileSet.has(lora.file)
        return (
          <div key={lora.file} className="grid grid-cols-1 gap-0.5">
            <div className="flex min-w-0 items-center gap-1">
              <span
                className={cn('min-w-0 flex-1 truncate text-xs', !hasFile && 'text-destructive')}
                title={hasFile ? lora.file : t('missing', { file: lora.file })}
              >
                {stripSafetensorsExt(lora.file)}
              </span>
              <Button
                type="button"
                variant="ghost"
                size="icon-xs"
                title={t('removeFile', { file: lora.file })}
                aria-label={t('removeFile', { file: lora.file })}
                className="size-9 text-muted-foreground"
                onClick={() => onChange(loras.filter((_, j) => j !== i))}
              >
                <X className="size-3" />
              </Button>
            </div>
            <div className="flex items-center gap-2">
              <Slider
                aria-label={t('fileStrength', { file: lora.file })}
                min={-1}
                max={2}
                step={0.05}
                value={[Math.min(2, Math.max(-1, lora.weight ?? 1))]}
                onValueChange={(v) => update(i, sliderFirst(v))}
                className="mr-1 flex-1"
              />
              <NumberField
                aria-label={t('fileStrength', { file: lora.file })}
                min={-4}
                max={4}
                step={0.05}
                value={lora.weight ?? 1}
                onValueChange={(v) => v !== null && update(i, v)}
                onValueCommitted={(v) => v === null && update(i, 0)}
                className="w-20 text-right tabular-nums desktop:w-16"
              />
            </div>
          </div>
        )
      })}
      <Combobox<string>
        items={addable}
        value={null}
        autoHighlight
        disabled={!addable.length}
        filter={matchesSearch}
        onValueChange={(v, details) => {
          if (v && details.reason === 'item-press') onChange([...loras, { file: v, weight: 1 }])
        }}
      >
        <ComboboxTrigger id={`${id}-lora-add`} className="font-mono text-muted-foreground">
          {files.length ? t('addLora') : t('noLoraFiles')}
        </ComboboxTrigger>
        <ComboboxContent className="font-mono">
          <ComboboxInput placeholder={t('searchLora')} aria-label={t('searchLora')} />
          <ComboboxEmpty>{t('noMatchingModels')}</ComboboxEmpty>
          <ComboboxList>
            {(file: string) => (
              <ComboboxItem key={file} value={file} title={file}>
                {file}
              </ComboboxItem>
            )}
          </ComboboxList>
        </ComboboxContent>
      </Combobox>
    </div>
  )
}

interface ModelSectionProps {
  params: GenerationSettings
  activeArch: ArchitectureInfo | undefined
  catalog: ModelsCatalog | undefined
  onRefreshModels: () => void
  isRefreshingModels: boolean
  onArchitectureChange: (arch: ArchitectureInfo) => void
  onComponentChange: (slotKey: string, value: string) => void
  onChange: <K extends keyof GenerationSettings>(k: K, v: GenerationSettings[K]) => void
  highlightedField: string | null
}

export function ModelSection({
  params,
  activeArch,
  catalog,
  onRefreshModels,
  isRefreshingModels,
  onArchitectureChange,
  onComponentChange,
  onChange,
  highlightedField,
}: ModelSectionProps) {
  const { t } = useTranslation()
  const id = useId()
  const defaults: SamplingOptions = activeArch?.defaults ?? {}
  const clipSkip = defaults.clip_skip == null ? null : (params.clip_skip ?? defaults.clip_skip)
  const prediction = defaults.prediction == null ? null : (params.prediction ?? defaults.prediction)
  const optionsHighlighted = highlightedField === 'options' || highlightedField === 'all'

  const archItems = catalog?.architectures.length
    ? catalog.architectures.map((arch) => ({ value: arch.id, label: arch.label }))
    : [{ value: params.architecture, label: params.architecture }]

  const predictionOptions = [
    { value: 'auto', label: t('predictionAuto') },
    { value: 'epsilon', label: 'Epsilon' },
    { value: 'v_prediction', label: 'V-Prediction' },
  ] as const

  return (
    <>
      <GroupHeading>{t('model')}</GroupHeading>
      <section className={cn('grid gap-3', highlightClass(highlightedField, 'model'))}>
        <div className="grid gap-0.5">
          <div className="flex items-center justify-between gap-2">
            <Label htmlFor={`${id}-arch`} className="text-xs text-muted-foreground">
              {t('modelArchitecture')}
            </Label>
            <Button
              type="button"
              variant="ghost"
              size="icon-xs"
              onClick={onRefreshModels}
              disabled={isRefreshingModels}
              title={t('refreshModels')}
              aria-label={t('refreshModels')}
              className="size-9 text-muted-foreground"
            >
              <RefreshCw className={cn('size-3', isRefreshingModels && 'animate-spin')} />
            </Button>
          </div>

          <Select
            value={params.architecture}
            items={archItems}
            onValueChange={(v) => {
              if (!v) return
              const found = catalog?.architectures.find((a) => a.id === v)
              if (found) onArchitectureChange(found)
            }}
          >
            <SelectTrigger id={`${id}-arch`}>
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {archItems.map((item) => (
                <SelectItem key={item.value} value={item.value}>
                  {item.label}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </div>

        {activeArch?.slots.map((slot) => {
          const folderFiles = catalog?.files[slot.folder] ?? []
          const downloadable = (slot.default_files ?? []).filter((f) => !folderFiles.includes(f))
          const selected = params.components?.[slot.key] ?? ''
          const isMissingCustom =
            Boolean(selected) && !folderFiles.includes(selected) && !downloadable.includes(selected)
          const labelOf = (v: string) => {
            if (v === '') return slot.required ? t('selectSafetensors') : t('builtInNone')
            if (isMissingCustom && v === selected) return t('missing', { file: selected })
            return v
          }
          const headValues = ['', ...(isMissingCustom ? [selected] : [])]
          const groups: SlotGroup[] = [
            { label: t('local'), items: folderFiles },
            { label: t('autoDownload'), items: downloadable },
          ].filter((g) => g.items.length)
          const slotGroups: SlotGroup[] = [{ label: null, items: headValues }, ...groups]

          return (
            <div key={slot.key} className="grid gap-1.5">
              <Label
                htmlFor={`${id}-comp-${slot.key}`}
                className="block text-xs text-muted-foreground"
              >
                {slot.label}
                {!slot.required && <span className="opacity-70">{t('optional')}</span>}
              </Label>
              <Combobox<string>
                items={slotGroups}
                value={selected}
                autoHighlight
                itemToStringLabel={labelOf}
                filter={(item, query) => matchesSearch(labelOf(item), query)}
                onValueChange={(v) => {
                  if (v !== null && v !== selected) onComponentChange(slot.key, v)
                }}
              >
                <ComboboxTrigger
                  id={`${id}-comp-${slot.key}`}
                  className={cn('font-mono', !selected && 'text-muted-foreground')}
                  title={labelOf(selected)}
                >
                  {labelOf(selected)}
                </ComboboxTrigger>
                <ComboboxContent className="font-mono">
                  <ComboboxInput placeholder={t('searchModel')} aria-label={t('searchModel')} />
                  <ComboboxEmpty>{t('noMatchingModels')}</ComboboxEmpty>
                  <ComboboxList>
                    {(group: SlotGroup) => (
                      <ComboboxGroup key={group.label ?? '__head__'} items={group.items}>
                        {group.label && <ComboboxGroupLabel>{group.label}</ComboboxGroupLabel>}
                        <ComboboxCollection>
                          {(item: string) => {
                            const label = labelOf(item)
                            return (
                              <ComboboxItem key={item} value={item} title={label}>
                                {label}
                              </ComboboxItem>
                            )
                          }}
                        </ComboboxCollection>
                      </ComboboxGroup>
                    )}
                  </ComboboxList>
                </ComboboxContent>
              </Combobox>
            </div>
          )
        })}

        {activeArch && (
          <LoraList
            id={id}
            loras={params.loras ?? []}
            files={catalog?.files[activeArch.lora_folder] ?? []}
            onChange={(next) => onChange('loras', next)}
          />
        )}
      </section>

      {MODEL_ADVANCED_KEYS.some((k) => defaults[k] != null) && (
        <AdvancedOptions
          changed={countChangedOptions(MODEL_ADVANCED_KEYS, params, defaults)}
          forceOpen={optionsHighlighted}
        >
          {clipSkip != null && (
            <NumberSetting
              id={`${id}-clip-skip`}
              label={t('clipSkip')}
              value={clipSkip}
              min={1}
              max={12}
              step={1}
              sliderMax={4}
              description={t('clipSkipDesc')}
              className={highlightClass(highlightedField, 'options')}
              onChange={(v) => onChange('clip_skip', v)}
            />
          )}

          {prediction != null && (
            <SelectSetting
              id={`${id}-prediction`}
              label={t('predictionType')}
              value={prediction}
              items={predictionOptions}
              className={highlightClass(highlightedField, 'options')}
              description={t('predictionDesc')}
              onValueChange={(v) => onChange('prediction', v as SamplingOptions['prediction'])}
            />
          )}
        </AdvancedOptions>
      )}
    </>
  )
}
