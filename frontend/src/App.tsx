import { useQuery, useQueryClient } from '@tanstack/react-query'
import { useEffect, useState } from 'react'
import {
  FINAL,
  cancelJob,
  createJob,
  getHealth,
  getImages,
  getModels,
  imageUrl,
  jobEventsUrl,
  type GenerateParams,
  type ImageMeta,
  type Job,
} from '@/api/client'
import { Button } from '@/components/ui/button'
import { Dialog, DialogContent, DialogTitle } from '@/components/ui/dialog'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Progress } from '@/components/ui/progress'
import { Slider } from '@/components/ui/slider'
import { Textarea } from '@/components/ui/textarea'

const DEFAULTS: GenerateParams = {
  model: 'stabilityai/sdxl-turbo',
  prompt: '',
  negative_prompt: '',
  width: 1024,
  height: 1024,
  steps: 4,
  cfg: 0,
  seed: null,
}

const first = (v: number | readonly number[]) => (typeof v === 'number' ? v : v[0])

export default function App() {
  const qc = useQueryClient()
  const health = useQuery({ queryKey: ['health'], queryFn: getHealth })
  const models = useQuery({ queryKey: ['models'], queryFn: getModels })
  const images = useQuery({ queryKey: ['images'], queryFn: getImages })

  const [params, setParams] = useState<GenerateParams>(DEFAULTS)
  const [job, setJob] = useState<Job | null>(null)
  const [submitError, setSubmitError] = useState<string | null>(null)
  const [selected, setSelected] = useState<ImageMeta | null>(null)

  const set = <K extends keyof GenerateParams>(k: K, v: GenerateParams[K]) =>
    setParams((p) => ({ ...p, [k]: v }))
  const busy = job !== null && !FINAL.includes(job.status)

  // Track the current job over SSE; refetch the gallery when it finishes
  useEffect(() => {
    if (!job?.id) return
    const es = new EventSource(jobEventsUrl(job.id))
    es.onmessage = (e) => {
      const j: Job = JSON.parse(e.data)
      setJob(j)
      if (FINAL.includes(j.status)) {
        es.close()
        if (j.status === 'done') {
          qc.invalidateQueries({ queryKey: ['images'] })
          qc.invalidateQueries({ queryKey: ['models'] }) // a first-time model shows up in the list once downloaded
        }
      }
    }
    return () => es.close()
  }, [job?.id, qc])

  async function generate() {
    setSubmitError(null)
    try {
      setJob(await createJob(params))
    } catch (e) {
      setSubmitError(String(e))
    }
  }

  function reuse(m: ImageMeta) {
    const { model, prompt, negative_prompt, width, height, steps, cfg, seed } = m
    setParams({ model, prompt, negative_prompt, width, height, steps, cfg, seed })
    setSelected(null)
  }

  const progress = job ? (job.step / job.params.steps!) * 100 : 0

  return (
    <div className="mx-auto grid min-h-dvh max-w-7xl gap-6 p-4 md:grid-cols-[22rem_1fr]">
      <form
        className="flex flex-col gap-4 md:sticky md:top-4 md:self-start"
        onSubmit={(e) => {
          e.preventDefault()
          generate()
        }}
      >
        <header className="flex items-baseline justify-between">
          <h1 className="text-xl font-semibold">Better Diffusion UI</h1>
          <span className="text-xs text-muted-foreground">
            {health.data?.gpu ?? (health.isError ? '後端未連線' : '…')}
          </span>
        </header>

        <div className="grid gap-1.5">
          <Label htmlFor="model">模型（Hugging Face repo）</Label>
          <Input
            id="model"
            list="models"
            value={params.model}
            onChange={(e) => set('model', e.target.value)}
          />
          <datalist id="models">
            {models.data?.map((m) => <option key={m} value={m} />)}
          </datalist>
        </div>

        <div className="grid gap-1.5">
          <Label htmlFor="prompt">Prompt</Label>
          <Textarea
            id="prompt"
            rows={4}
            required
            value={params.prompt}
            onChange={(e) => set('prompt', e.target.value)}
          />
        </div>

        <div className="grid gap-1.5">
          <Label htmlFor="negative">Negative prompt</Label>
          <Textarea
            id="negative"
            rows={2}
            value={params.negative_prompt}
            onChange={(e) => set('negative_prompt', e.target.value)}
          />
        </div>

        <div className="grid grid-cols-2 gap-3">
          {(['width', 'height'] as const).map((k) => (
            <div key={k} className="grid gap-1.5">
              <Label htmlFor={k}>{k === 'width' ? '寬' : '高'}</Label>
              <Input
                id={k}
                type="number"
                min={256}
                max={2048}
                step={64}
                value={params[k]}
                onChange={(e) => set(k, e.target.valueAsNumber)}
              />
            </div>
          ))}
        </div>

        <div className="grid gap-2">
          <Label>Steps：{params.steps}</Label>
          <Slider
            min={1}
            max={80}
            value={[params.steps!]}
            onValueChange={(v) => set('steps', first(v))}
          />
        </div>

        <div className="grid gap-2">
          <Label>CFG：{params.cfg}</Label>
          <Slider
            min={0}
            max={20}
            step={0.5}
            value={[params.cfg!]}
            onValueChange={(v) => set('cfg', first(v))}
          />
        </div>

        <div className="grid gap-1.5">
          <Label htmlFor="seed">Seed</Label>
          <Input
            id="seed"
            type="number"
            min={0}
            placeholder="隨機"
            value={params.seed ?? ''}
            onChange={(e) => set('seed', e.target.value === '' ? null : e.target.valueAsNumber)}
          />
        </div>

        {/* On mobile, keep the generate button pinned to the bottom of the screen */}
        <div className="sticky bottom-0 -mx-4 grid gap-2 bg-background/90 px-4 py-3 backdrop-blur md:static md:m-0 md:p-0">
          {busy ? (
            <Button type="button" variant="outline" size="lg" onClick={() => cancelJob(job.id)}>
              取消
            </Button>
          ) : (
            <Button type="submit" size="lg">
              生成
            </Button>
          )}
          {busy && (
            <div className="grid gap-1 text-xs text-muted-foreground">
              <Progress value={progress} />
              {job.status === 'queued'
                ? '排隊中…'
                : job.step === 0
                  ? '載入模型中（第一次使用會先下載）…'
                  : `${job.step} / ${job.params.steps}`}
            </div>
          )}
          {(job?.error || submitError) && (
            <p role="alert" className="text-sm text-destructive">
              {job?.error ?? submitError}
            </p>
          )}
        </div>
      </form>

      <main>
        {images.data?.length === 0 && (
          <p className="text-sm text-muted-foreground">還沒有圖片，輸入 prompt 開始生成。</p>
        )}
        <ul className="grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-4">
          {images.data?.map((m) => (
            <li key={m.id}>
              <button
                type="button"
                className="block w-full overflow-hidden rounded-lg"
                onClick={() => setSelected(m)}
              >
                <img
                  src={imageUrl(m.id)}
                  alt={m.prompt}
                  loading="lazy"
                  className="aspect-square w-full object-cover transition hover:scale-105"
                />
              </button>
            </li>
          ))}
        </ul>
      </main>

      <Dialog open={selected !== null} onOpenChange={(open) => !open && setSelected(null)}>
        {selected && (
          <DialogContent className="max-h-[95dvh] overflow-y-auto sm:max-w-3xl">
            <DialogTitle className="sr-only">圖片資訊</DialogTitle>
            <img src={imageUrl(selected.id)} alt={selected.prompt} className="w-full rounded-md" />
            <p className="text-sm whitespace-pre-wrap">{selected.prompt}</p>
            <p className="text-xs text-muted-foreground">
              {selected.model} · {selected.width}×{selected.height} · {selected.steps} steps · CFG{' '}
              {selected.cfg} · Seed {selected.seed} · {selected.duration_sec}s
            </p>
            <div className="flex gap-2">
              <Button onClick={() => reuse(selected)}>使用這組參數</Button>
              <Button variant="outline" render={<a href={imageUrl(selected.id)} download />}>
                下載
              </Button>
            </div>
          </DialogContent>
        )}
      </Dialog>
    </div>
  )
}
