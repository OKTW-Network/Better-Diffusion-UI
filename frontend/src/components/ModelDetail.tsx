import { useMutation, useQuery } from '@tanstack/react-query'
import {
  ArrowLeft,
  Check,
  ImageMinus,
  ImagePlus,
  ImageUp,
  Loader2,
  Plus,
  ScanSearch,
  Trash2,
} from 'lucide-react'
import { useRef, useState } from 'react'
import { useTranslation } from 'react-i18next'
import {
  deleteModel,
  deleteModelCover,
  getModelHeader,
  identifyModel,
  modelCoverUrl,
  setModelCover,
  updateModelMeta,
  type ModelEntry,
} from '@/api/client'
import { modelHeaderKey } from '@/api/queryKeys'
import { CoverImage } from '@/components/CoverImage'
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from '@/components/ui/alert-dialog'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Textarea } from '@/components/ui/textarea'
import { cn, formatBytes, stripSafetensorsExt } from '@/lib/utils'

function Chip({ text, onClick }: { text: string; onClick: () => void }) {
  const { t } = useTranslation()
  return (
    <button
      type="button"
      title={t('insertIntoPrompt')}
      onClick={onClick}
      className="max-w-full truncate rounded-md border border-border/80 bg-muted/50 px-1.5 py-0.5 font-mono text-[11px] hover:border-primary/60 hover:bg-primary/10"
    >
      {text}
    </button>
  )
}

interface ModelDetailProps {
  entry: ModelEntry
  currentImageId: string | null
  applied: boolean
  onBack: () => void
  onChanged: (e: ModelEntry) => void
  onDeleted: () => void
  onUse: () => void
  onInsertPrompt: (text: string) => void
}

export function ModelDetail({
  entry,
  currentImageId,
  applied,
  onBack,
  onChanged,
  onDeleted,
  onUse,
  onInsertPrompt,
}: ModelDetailProps) {
  const { t } = useTranslation()
  const fileInput = useRef<HTMLInputElement>(null)
  const isLora = entry.folder.endsWith('/lora')
  const triggerWords = entry.meta.trigger_words ?? []
  const savedFields = (meta: ModelEntry['meta']) => {
    const words = (meta.trigger_words ?? []).join(', ')
    return { words, defaultPrompt: meta.default_prompt || (!isLora ? words : ''), notes: meta.notes ?? '' }
  }
  const saved = savedFields(entry.meta)
  const [words, setWords] = useState(saved.words)
  const [defaultPrompt, setDefaultPrompt] = useState(saved.defaultPrompt)
  const [weight, setWeight] = useState(entry.meta.preferred_weight?.toString() ?? '')
  const [notes, setNotes] = useState(saved.notes)
  const [notFound, setNotFound] = useState(false)
  const [confirmDelete, setConfirmDelete] = useState(false)
  const header = useQuery({
    queryKey: modelHeaderKey(entry),
    queryFn: () => getModelHeader(entry),
    staleTime: 5 * 60_000,
  })
  const c = entry.meta.civitai

  const action = useMutation({
    mutationFn: (fn: () => Promise<ModelEntry>) => fn(),
    onSuccess: onChanged,
  })
  const deleteMutation = useMutation({
    mutationFn: () => deleteModel(entry),
    onSuccess: onDeleted,
    onSettled: () => setConfirmDelete(false),
  })
  const syncFields = (next: ModelEntry) => {
    const s = savedFields(next.meta)
    setWords(s.words)
    setDefaultPrompt(s.defaultPrompt)
    setWeight(next.meta.preferred_weight?.toString() ?? '')
    setNotes(s.notes)
  }
  const parsedWeight = weight.trim() === '' ? null : Number(weight)
  const editedSince = (meta: ModelEntry['meta']) => {
    const s = savedFields(meta)
    return (
      (isLora
        ? words !== s.words || parsedWeight !== (meta.preferred_weight ?? null)
        : defaultPrompt !== s.defaultPrompt) || notes !== s.notes
    )
  }
  const dirty = editedSince(entry.meta)
  // another tab saved this model: take its values unless this form has unsaved edits
  const [shownMeta, setShownMeta] = useState(entry.meta)
  if (entry.meta !== shownMeta) {
    setShownMeta(entry.meta)
    if (!editedSince(shownMeta)) syncFields(entry)
  }
  const save = () =>
    action.mutate(
      () =>
        updateModelMeta(entry, {
          trigger_words: isLora ? words.split(',').map((w) => w.trim()).filter(Boolean) : [],
          default_prompt: isLora ? '' : defaultPrompt.trim(),
          preferred_weight: isLora && parsedWeight !== null && Number.isFinite(parsedWeight) ? parsedWeight : null,
          notes,
        }),
      { onSuccess: syncFields },
    )

  const triggerWordSet = isLora ? new Set(triggerWords) : null
  const headerTags = (header.data?.tags ?? []).filter((tag) => !triggerWordSet?.has(tag))
  const mutating = action.isPending || deleteMutation.isPending
  const mutationError = action.error ?? deleteMutation.error
  const useLabel = isLora ? t('addToLoras') : t('useModel')
  const displayName = stripSafetensorsExt(entry.name)

  return (
    <div className="visible absolute inset-0 flex flex-col">
      <div className="flex items-center gap-1 border-b px-2 py-1.5">
        <Button type="button" variant="ghost" size="icon-sm" aria-label={t('back')} title={t('back')} onClick={onBack}>
          <ArrowLeft />
        </Button>
        <span className="min-w-0 flex-1 truncate text-xs font-medium" title={entry.name}>
          {displayName}
        </span>
        <Button
          type="button"
          variant="ghost"
          size="icon-sm"
          aria-label={t('deleteModel')}
          title={t('deleteModel')}
          disabled={mutating}
          className="text-muted-foreground hover:text-destructive"
          onClick={() => setConfirmDelete(true)}
        >
          <Trash2 />
        </Button>
      </div>
      <div className="thin-scrollbar flex min-h-0 flex-1 flex-col gap-3 overflow-y-auto p-3 *:shrink-0">
        <CoverImage
          src={entry.cover != null ? modelCoverUrl(entry) : null}
          nsfw={entry.meta.cover_nsfw}
          alt={displayName}
          className="aspect-[3/4] w-full rounded-lg border border-border/60"
        />
        <div className="flex gap-1">
          <Button
            type="button"
            variant="secondary"
            size="icon-sm"
            aria-label={t('coverFromImage')}
            title={t('coverFromImage')}
            disabled={!currentImageId || mutating}
            onClick={() => currentImageId && action.mutate(() => setModelCover(entry, { imageId: currentImageId }))}
          >
            <ImagePlus />
          </Button>
          <Button
            type="button"
            variant="secondary"
            size="icon-sm"
            aria-label={t('uploadCover')}
            title={t('uploadCover')}
            disabled={mutating}
            onClick={() => fileInput.current?.click()}
          >
            <ImageUp />
          </Button>
          <Button
            type="button"
            variant="secondary"
            size="icon-sm"
            aria-label={t('removeCover')}
            title={t('removeCover')}
            disabled={entry.cover == null || mutating}
            onClick={() => action.mutate(() => deleteModelCover(entry))}
          >
            <ImageMinus />
          </Button>
          <input
            ref={fileInput}
            type="file"
            accept="image/*"
            hidden
            onChange={(e) => {
              const file = e.target.files?.[0]
              e.target.value = ''
              if (file) action.mutate(() => setModelCover(entry, { file }))
            }}
          />
          <Button
            type="button"
            variant="secondary"
            size="sm"
            className="ml-auto"
            disabled={mutating}
            title={t('identifyHint')}
            onClick={() =>
              action.mutate(
                async () => {
                  setNotFound(false)
                  const r = await identifyModel(entry)
                  setNotFound(!r.found)
                  return r.entry
                },
                { onSuccess: syncFields },
              )
            }
          >
            {action.isPending ? <Loader2 className="animate-spin" /> : <ScanSearch />}
            {t('identify')}
          </Button>
        </div>
        <Button
          type="button"
          variant={applied ? 'secondary' : 'default'}
          size="sm"
          className={cn(applied && 'border border-emerald-500/40 text-emerald-600 dark:text-emerald-400')}
          onClick={onUse}
        >
          {applied ? <Check /> : <Plus />}
          {applied ? t('applied') : useLabel}
        </Button>
        {mutationError && <p className="text-xs break-words text-destructive">{String(mutationError)}</p>}
        {notFound && <p className="text-xs text-muted-foreground">{t('notOnCivitai')}</p>}

        <dl className="grid grid-cols-[auto_1fr] gap-x-2 gap-y-1 text-xs">
          <dt className="text-muted-foreground">{t('folder')}</dt>
          <dd className="truncate font-mono">{entry.folder}</dd>
          <dt className="text-muted-foreground">{t('fileSize')}</dt>
          <dd className="tabular-nums">{formatBytes(entry.size)}</dd>
          {c && (
            <>
              <dt className="text-muted-foreground">Civitai</dt>
              <dd className="min-w-0">
                <a
                  href={`https://civitai.com/models/${c.model_id}?modelVersionId=${c.version_id}`}
                  target="_blank"
                  rel="noreferrer"
                  className="block truncate text-primary hover:underline"
                  title={`${c.model_name} · ${c.version_name}`}
                >
                  {c.model_name} · {c.version_name}
                </a>
              </dd>
              <dt className="text-muted-foreground">{t('baseModel')}</dt>
              <dd>{c.base_model}</dd>
            </>
          )}
        </dl>

        {isLora ? (
          <>
            {triggerWords.length > 0 && (
              <div className="flex flex-wrap gap-1">
                {triggerWords.map((w) => (
                  <Chip key={w} text={w} onClick={() => onInsertPrompt(w)} />
                ))}
              </div>
            )}

            <div className="grid gap-1.5">
              <Label htmlFor="model-trigger-words" className="text-xs text-muted-foreground">
                {t('triggerWords')}
              </Label>
              <Input
                id="model-trigger-words"
                value={words}
                onChange={(e) => setWords(e.target.value)}
                placeholder={t('triggerWordsPlaceholder')}
                className="font-mono"
              />
            </div>
            <div className="grid gap-1.5">
              <Label htmlFor="model-weight" className="text-xs text-muted-foreground">
                {t('preferredWeight')}
              </Label>
              <Input
                id="model-weight"
                type="number"
                step={0.05}
                min={-4}
                max={4}
                value={weight}
                onChange={(e) => setWeight(e.target.value)}
                placeholder="1"
              />
            </div>
          </>
        ) : (
          <div className="grid gap-1.5">
            <div className="flex items-center justify-between gap-2">
              <Label htmlFor="model-default-prompt" className="text-xs text-muted-foreground">
                {t('defaultPrompt')}
              </Label>
              {defaultPrompt.trim() && (
                <Button
                  type="button"
                  variant="ghost"
                  size="xs"
                  onClick={() => onInsertPrompt(defaultPrompt.trim())}
                >
                  <Plus className="size-3" />
                  {t('insertIntoPrompt')}
                </Button>
              )}
            </div>
            <Textarea
              id="model-default-prompt"
              value={defaultPrompt}
              onChange={(e) => setDefaultPrompt(e.target.value)}
              placeholder={t('defaultPromptPlaceholder')}
            />
          </div>
        )}
        <div className="grid gap-1.5">
          <Label htmlFor="model-notes" className="text-xs text-muted-foreground">
            {t('notes')}
          </Label>
          <Textarea id="model-notes" value={notes} onChange={(e) => setNotes(e.target.value)} />
        </div>
        {dirty && (
          <Button type="button" size="sm" disabled={mutating} onClick={save}>
            {t('save')}
          </Button>
        )}

        {headerTags.length > 0 && (
          <div className="grid gap-1.5">
            <p className="text-xs text-muted-foreground">{t('trainingTags')}</p>
            <div className="flex flex-wrap gap-1">
              {headerTags.map((w) => (
                <Chip key={w} text={w} onClick={() => onInsertPrompt(w)} />
              ))}
            </div>
          </div>
        )}
      </div>

      <AlertDialog
        open={confirmDelete}
        onOpenChange={(open) => {
          if (!open && !deleteMutation.isPending) setConfirmDelete(false)
        }}
      >
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>{t('deleteModelTitle')}</AlertDialogTitle>
            <AlertDialogDescription>{t('deleteModelDesc', { name: entry.name })}</AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel disabled={deleteMutation.isPending}>{t('cancel')}</AlertDialogCancel>
            <AlertDialogAction
              variant="destructive"
              disabled={deleteMutation.isPending}
              onClick={() => deleteMutation.mutate()}
            >
              {deleteMutation.isPending ? t('deleting') : t('delete')}
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </div>
  )
}
