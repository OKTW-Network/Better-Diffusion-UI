import { useQueryClient } from '@tanstack/react-query'
import { useRef, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { cancelJob, createJob, getJob, type GenerateParams, type ImageMeta, type Job, type JobStage, type TimingKey } from '@/api/client'
import { addImages, isFinal, jobsAhead, lastRoundImages, mergeJob } from '@/api/events'
import { IMAGES_KEY } from '@/api/queryKeys'
import { useServerEvents } from '@/hooks/useServerEvents'
import { activityCompact, activityText, phaseText, stageLabel } from '@/i18n'
import { jobProgress } from '@/lib/generation'

export interface JobStatusView {
  stage: Job['stage']
  stageLabel: string
  stages: JobStage[]
  stageDurations: Partial<Record<JobStage, number>>
  overheadDurations: Partial<Record<TimingKey, number>>
  stageStartedAt: number | null
  clockOffset: number
  text: string | null
  detail: string | null
  progress: number | null
  batchProgress: { current: number; total: number } | null
}

interface UseGenerationJobOptions {
  initialJobId: string | undefined
  onJobImages: (images: ImageMeta[]) => void
  onImageDeleted: (id: string) => void
}

export function useGenerationJob({
  initialJobId,
  onJobImages,
  onImageDeleted,
}: UseGenerationJobOptions) {
  const { t } = useTranslation()
  const qc = useQueryClient()

  const [job, setJob] = useState<Job | null>(null)
  const [submitting, setSubmitting] = useState(false)
  const [cancellingId, setCancellingId] = useState<string | null>(null)
  const [submitError, setSubmitError] = useState<string | null>(null)
  const [restoringJobId, setRestoringJobId] = useState(initialJobId)

  const submittingRef = useRef(false)
  const trackedJobIdRef = useRef<string | null>(null) // set before the render that shows the job
  const resumeSeqRef = useRef(0) // a newer snapshot supersedes an earlier one's pending resume

  const unfinished = job !== null && !isFinal(job)
  const activeJobId = unfinished ? job.id : restoringJobId

  // Full state of this tab's job, from a snapshot or a fetch; shows any saved images
  function adoptJob(j: Job) {
    trackedJobIdRef.current = j.id
    setJob((cur) => (cur === null || cur.id === j.id ? mergeJob(cur ?? undefined, j) : cur))
    const images = j.images ?? []
    if (images.length === 0) return
    onJobImages(lastRoundImages(images, j.params.batch_size ?? 1))
    // they may have finished after the history was fetched, with no stream open to report them
    qc.setQueryData<ImageMeta[]>(IMAGES_KEY, (list) => addImages(list, images))
  }

  // a pending resume of an earlier job must not take over the screen once the user moved on
  function stopResume() {
    resumeSeqRef.current++
    setRestoringJobId(undefined)
  }

  const serverEvents = useServerEvents({
    onJob: (u) => {
      // the updater, not the rendered `job`: a message may come between createJob's response and the next render
      setJob((cur) => (cur?.id === u.id ? mergeJob(cur, u) : cur))
      if (u.images !== undefined && (u.id === job?.id || u.id === trackedJobIdRef.current)) {
        onJobImages(lastRoundImages(u.images, u.params.batch_size ?? 1))
      }
    },
    // On every (re)connect: resume the job this tab tracks, also one running before a reload (e.g. a tab
    // discarded while sleeping); one missing from the snapshot finished while no stream was open
    onSnapshot: (active) => {
      const seq = ++resumeSeqRef.current
      const id = activeJobId
      if (!id) return
      const found = active.find((j) => j.id === id)
      if (found) {
        adoptJob(found)
        setRestoringJobId(undefined)
        return
      }
      const resume = async () => {
        let j: Job | null
        try {
          j = await getJob(id)
        } catch {
          window.setTimeout(() => seq === resumeSeqRef.current && void resume(), 3000)
          return
        }
        if (seq !== resumeSeqRef.current) return
        if (j) adoptJob(j)
        else setJob((cur) => (cur?.id === id ? { ...cur, status: 'error', error: t('lostConnection') } : cur))
        setRestoringJobId(undefined)
      }
      void resume()
    },
    onImageDeleted,
    jobId: activeJobId,
  })

  // the job's state is unknown while the server is unreachable; resumed on reconnect if it still exists
  const connectionLost = unfinished && serverEvents.status === 'offline'
  const busy = unfinished && !connectionLost
  // a job submitted without a stream would run unseen
  const disconnected = serverEvents.status !== 'open'
  const cancelling = busy && cancellingId === job.id
  const ahead = busy && job.status === 'queued' ? jobsAhead(serverEvents.activeJobIds, job.id) : 0

  function describeJob(j: Job): JobStatusView {
    const stages = (j.stages ?? []) as JobStage[]
    const durations = (j.stage_durations ?? {}) as Partial<Record<JobStage, number>>
    const overheadDurations = (j.overhead_durations ?? {}) as Partial<Record<TimingKey, number>>
    const batchCount = j.params.batch_count ?? 1
    const batchProgress =
      batchCount > 1
        ? { current: Math.min((j.batch_index ?? 0) + 1, batchCount), total: batchCount }
        : null
    const base = {
      stage: j.stage,
      stageLabel: stageLabel(j.stage),
      stages,
      stageDurations: durations,
      overheadDurations,
      stageStartedAt: j.stage_started_at ?? null,
      clockOffset: serverEvents.clockOffset,
      progress: jobProgress(j),
      batchProgress,
    }

    if (j.status === 'queued') {
      return { ...base, text: ahead > 0 ? t('jobsAhead', { count: ahead }) : null, detail: null }
    }
    if (j.stage == null) {
      return { ...base, text: null, detail: null }
    }
    if (j.stage === 'generating') {
      if (j.step > 0) {
        const total = j.total_steps ?? j.params.steps
        const parts: string[] = []
        const rate = j.step_rate
        if (rate) {
          parts.push(rate >= 1 ? `${rate.toFixed(2)} it/s` : `${(1 / rate).toFixed(2)} s/it`)
          if (total > j.step) parts.push(t('secondsLeft', { n: Math.ceil((total - j.step) / rate) }))
        }
        const act = activityCompact(j)
        if (act) parts.push(act)
        return { ...base, text: `${j.step} / ${total}`, detail: parts.length > 0 ? parts.join(' · ') : null }
      }
      const primary = activityText(j) ?? phaseText(j)
      return { ...base, text: primary ? primary[0] : t('statusPreparing'), detail: primary ? primary[1] : null }
    }

    const phase = phaseText(j)
    const act = activityCompact(j)
    const detailParts = [phase ? phase[1] : null, act].filter(Boolean)
    return { ...base, text: phase ? phase[0] : null, detail: detailParts.length > 0 ? detailParts.join(' · ') : null }
  }

  const statusView = busy ? describeJob(job) : null

  let error = submitError
  if (!error && connectionLost) error = t('lostConnection')
  else if (!error && job?.status === 'error') error = job.error ?? t('generationFailed')

  // outside submit's try: React Compiler skips hooks/components with conditionals inside try/catch
  function showCreatedJob(created: Job) {
    stopResume()
    trackedJobIdRef.current = created.id
    // its first messages (state, previews) may have arrived before this response
    const known = serverEvents.knownJob(created.id)
    const merged = known ? mergeJob(created, known) : created
    setJob(merged)
    onJobImages(lastRoundImages(merged.images ?? [], merged.params.batch_size ?? 1))
  }

  async function submit(params: GenerateParams, calibrate = false): Promise<void> {
    if (busy || disconnected || submittingRef.current) return
    setSubmitError(null)
    submittingRef.current = true
    setSubmitting(true)
    try {
      showCreatedJob(await createJob(params, calibrate))
    } catch (e) {
      setSubmitError(String(e))
    }
    submittingRef.current = false
    setSubmitting(false)
  }

  function cancel() {
    if (!job || cancelling) return
    const id = job.id
    setCancellingId(id)
    cancelJob(id).catch((e) => {
      setCancellingId((cur) => (cur === id ? null : cur))
      setSubmitError(String(e))
    })
  }

  function dismissError() {
    if (submitError !== null) setSubmitError(null)
    else if (job?.status === 'error') setJob(null)
  }

  return {
    job,
    activeJobId,
    busy,
    submitting,
    cancelling,
    disconnected,
    connectionStatus: serverEvents.status,
    statusView,
    error,
    submit,
    cancel,
    dismissError: submitError !== null || !connectionLost ? dismissError : undefined,
    reportError: setSubmitError,
  }
}
