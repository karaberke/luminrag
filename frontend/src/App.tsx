import BrandMark from './components/BrandMark'
import { lazy, Suspense, useCallback, useEffect, useLayoutEffect, useMemo, useReducer, useRef, useState, useSyncExternalStore } from 'react'
import { liveQuery } from 'dexie'
import type { EvidenceChunk, GraphChangedDetail, Message } from './types'
import MessageBubble from './components/MessageBubble'
import QueryInput from './components/QueryInput'
import UploadModal, { type UploadCapabilities } from './components/UploadModal'
import UploadActivity from './components/UploadActivity'
import Modal from './components/Modal'
import AccessGate from './components/AccessGate'
import SettingsModal from './components/SettingsModal'
import WorkspaceToolbar from './components/WorkspaceToolbar'
import { ExampleBrowser, ExampleGallery, type ExampleSelection } from './examples/ExampleBrowser'
import { useWorkspaceSession } from './hooks/useWorkspaceSession'
import {
  ApiError,
  apiFetch,
  apiJson,
  apiRequest,
  errorMessage,
  isAbortError,
  isAuthError,
} from './utils/api'
import { endSession, fetchAuthStatus, observeSessionStatus } from './utils/auth'
import type { GraphTab } from './utils/graph'
import { emptyAnswerGraph, reduceAnswerGraph } from './utils/answerGraph'
import { activeWorkspaceId, clearWorkspaceData, db, hasCachedMaterials, hasPendingOriginals, initializeStorage, invalidateWorkspaceCache, pendingIngestJobs, preloadSources, settleIngestOriginals, withOriginalsLock, workspaceGeneration } from './storage/db'
import { scheduleWorkspaceSave } from './utils/workspaces'
import { finishOpenRouterConnection, getLlmSettings, loadLlmSettings } from './utils/settings'
import { resetGraphHistory } from './components/graph/useGraphStore'
import { DEFAULT_QUERY_SETTINGS, queryWorkspace, type QuerySettings } from './utils/query'
import { useReadingSize } from './hooks/useReadingSize'
import type { CSSProperties } from 'react'

const WorkspaceGraph = lazy(() => import('./components/WorkspaceGraph'))
const noHops: readonly string[] = []
const SourceViewer = lazy(() => import('./components/source/SourceViewer'))

/** connecting: waking server / checking status · locked: access key needed · error: status check failed */
type AuthPhase = 'connecting' | 'locked' | 'error' | 'ready'

interface IngestJobState {
  id: string
  stage: string
  outcome?: 'failed' | 'ready'
}

const ingestJobKey = (workspaceId = activeWorkspaceId()) => `lumin-ingest-job:${workspaceId}`
const ingestCommitKey = (workspaceId: string) => `lumin-ingest-commit:${workspaceId}`
const workspaceClearedKey = (workspaceId: string) => `lumin-workspace-cleared:${workspaceId}`
const HEALTH_TIMEOUT_MS = 10_000
const HEALTH_RETRY_MS = 3000

const graphMedia = '(max-width: 899px)'
function subscribeGraphViewport(onChange: () => void) {
  const query = window.matchMedia(graphMedia)
  query.addEventListener('change', onChange)
  return () => query.removeEventListener('change', onChange)
}
const graphCoversScreen = () => window.matchMedia(graphMedia).matches

function generateId() {
  return Math.random().toString(36).slice(2)
}

export default function App() {
  const [messages, setMessages] = useState<Message[]>([])
  const [messagesLoadedFor, setMessagesLoadedFor] = useState<string | null>(null)
  const [hosted, setHosted] = useState(false)
  const [uploadFeatures, setUploadFeatures] = useState<UploadCapabilities>({})
  const [recoveredWorkspace, setRecoveredWorkspace] = useState<string | null>(null)
  const [settingsOpen, setSettingsOpen] = useState(false)
  const [example, setExample] = useState<ExampleSelection | null>(null)
  const [activeSource, setActiveSource] = useState<EvidenceChunk | null>(null)
  const [providerReady, setProviderReady] = useState(false)
  const [storageError, setStorageError] = useState<string | null>(null)
  const [answerGraph, dispatchGraph] = useReducer(reduceAnswerGraph, activeWorkspaceId(), emptyAnswerGraph)
  const [graphRevision, setGraphRevision] = useState(0)
  const [graphVisit, setGraphVisit] = useState(0)
  const [hasGraphNodes, setHasGraphNodes] = useState(false)
  const [readingSize, setReadingSize] = useReadingSize()
  const [loading, setLoading] = useState(false)
  const [querySettings, setQuerySettings] = useState<QuerySettings>({ ...DEFAULT_QUERY_SETTINGS })
  const [graphOpen, setGraphOpen] = useState(false)
  const narrowViewport = useSyncExternalStore(subscribeGraphViewport, graphCoversScreen, () => false)
  const [graphScope, setGraphScope] = useState<GraphTab>('full')
  const [graphError, setGraphError] = useState<string | null>(null)
  const [hasMaterials, setHasMaterials] = useState(false)
  const [maximized, setMaximized] = useState(false)
  const [fullscreen, setFullscreen] = useState(false)
  const [isGraphLoading, setIsGraphLoading] = useState(true)
  const [uploadOpen, setUploadOpen] = useState(false)
  const [clearing, setClearing] = useState(false)
  const [clearDataOpen, setClearDataOpen] = useState(false)
  const [authPhase, setAuthPhase] = useState<AuthPhase>('connecting')
  const [authError, setAuthError] = useState<string | null>(null)
  const [tokenRequired, setTokenRequired] = useState(false)
  const [connectAttempt, setConnectAttempt] = useState(0)
  const [wakingUp, setWakingUp] = useState(false)
  const [suggestions, setSuggestions] = useState<string[]>([])
  const [ingestJob, setIngestJob] = useState<IngestJobState | null>(() => {
    const id = localStorage.getItem(ingestJobKey())
    return id ? { id, stage: 'Connecting…' } : null
  })
  const feedRef = useRef<HTMLDivElement>(null)
  const sourceScroll = useRef<number | null>(null)
  const sourceOrigin = useRef<HTMLElement | null>(null)
  const graphOrigin = useRef<HTMLElement | null>(null)
  const graphLoadRef = useRef<AbortController | null>(null)
  const suggestionsLoadRef = useRef<AbortController | null>(null)
  const queryAbortRef = useRef<AbortController | null>(null)
  const observedIngestCommits = useRef(new Set<string>())
  const needsProvider = hosted && !providerReady && authPhase === 'ready'
  const canConnect = authPhase === 'ready' && (!hosted || providerReady || recoveredWorkspace === activeWorkspaceId())

  useEffect(() => {
    if (!needsProvider) return
    let disposed = false
    async function recoverPendingWork() {
      try {
        await initializeStorage()
        const id = activeWorkspaceId()
        const pending = await hasPendingOriginals(id)
        if (!disposed && id === activeWorkspaceId()) {
          setRecoveredWorkspace(pending || localStorage.getItem(ingestJobKey(id)) ? id : null)
        }
      } catch (error) {
        if (!disposed) setStorageError(errorMessage(error))
      }
    }
    void recoverPendingWork()
    window.addEventListener('lumin-workspace-changed', recoverPendingWork)
    return () => { disposed = true; window.removeEventListener('lumin-workspace-changed', recoverPendingWork) }
  }, [needsProvider])

  const resumeIngestJobs = useCallback(async (ownerWorkspace: string, outcome?: IngestJobState) => {
    const pending = await pendingIngestJobs(ownerWorkspace)
    const legacy = localStorage.getItem(ingestJobKey(ownerWorkspace))
    if (activeWorkspaceId() !== ownerWorkspace) return
    setIngestJob((current) => {
      if (current && !current.outcome && (pending.includes(current.id) || current.id === legacy)) return current
      const next = pending[0] ?? legacy
      if (next) return { id: next, stage: 'Connecting…' }
      return outcome ?? (current?.outcome ? current : null)
    })
  }, [])

  const finishIngestJob = useCallback(async (ownerWorkspace: string, jobId: string, outcome?: IngestJobState) => {
    const key = ingestJobKey(ownerWorkspace)
    if (localStorage.getItem(key) === jobId) localStorage.removeItem(key)
    await resumeIngestJobs(ownerWorkspace, outcome)
  }, [resumeIngestJobs])

  useEffect(() => {
    let disposed = false
    const settings = () => {
      const { provider, key, smartModel } = getLlmSettings()
      setProviderReady(!!key)
      const answerModel = key || provider === 'ollama' ? { provider, id: smartModel } : undefined
      setQuerySettings(previous => ({ ...previous, answerModel }))
    }
    loadLlmSettings().then(() => finishOpenRouterConnection()).then(() => {
      if (!disposed) settings()
    }).catch((error) => { if (!disposed) { setStorageError(errorMessage(error)); setSettingsOpen(true) } })
    const failure = (event: Event) => setStorageError(String((event as CustomEvent).detail))
    const save = (event: Event) => scheduleWorkspaceSave((event as CustomEvent<string>).detail)
    const source = (event: Event) => {
      sourceOrigin.current = document.activeElement instanceof HTMLElement ? document.activeElement : null
      sourceScroll.current = feedRef.current?.scrollTop ?? null
      setActiveSource((event as CustomEvent<EvidenceChunk>).detail)
    }
    window.addEventListener('lumin-settings-changed', settings)
    window.addEventListener('lumin-storage-error', failure)
    window.addEventListener('lumin-workspace-mutated', save)
    window.addEventListener('lumin-open-source', source)
    return () => { disposed = true; window.removeEventListener('lumin-settings-changed', settings); window.removeEventListener('lumin-storage-error', failure); window.removeEventListener('lumin-workspace-mutated', save); window.removeEventListener('lumin-open-source', source) }
  }, [])

  const cancelGraphLoad = useCallback(() => {
    graphLoadRef.current?.abort()
    graphLoadRef.current = null
    setIsGraphLoading(false)
  }, [])

  const cancelActiveQuery = useCallback(() => {
    queryAbortRef.current?.abort()
    queryAbortRef.current = null
    setLoading(false)
  }, [])

  // Expiry, disconnect and dataset deletion all discard the same protected state.
  const resetLoadedData = useCallback(() => {
    cancelGraphLoad()
    suggestionsLoadRef.current?.abort()
    suggestionsLoadRef.current = null
    cancelActiveQuery()
    setSuggestions([])
    observedIngestCommits.current.clear()
    setIngestJob(null)
    setUploadOpen(false)
    graphOrigin.current = null
    setGraphOpen(false)
    setSettingsOpen(false)
    setClearDataOpen(false)
    setFullscreen(false)
    setGraphError(null)
    setHasMaterials(false)
    sourceScroll.current = null
    sourceOrigin.current = null
    setActiveSource(null)
    setHasGraphNodes(false)
    setMessagesLoadedFor(null)
    setMessages([])
    dispatchGraph({ type: 'reset', workspaceId: activeWorkspaceId() })
  }, [cancelGraphLoad, cancelActiveQuery])

  const showClearedWorkspace = useCallback((id: string) => {
    resetGraphHistory()
    resetLoadedData()
    setMessagesLoadedFor(id)
    setIsGraphLoading(false)
  }, [resetLoadedData])

  useEffect(() => () => {
    graphLoadRef.current?.abort()
    suggestionsLoadRef.current?.abort()
    queryAbortRef.current?.abort()
    graphLoadRef.current = null
    suggestionsLoadRef.current = null
    queryAbortRef.current = null
  }, [])

  // ---------------------------------------------------------------------------
  // Connection + auth: poll /api/health until the server is awake, then ask
  // /api/auth/status whether we need an access key before loading anything.
  // ---------------------------------------------------------------------------
  useEffect(() => {
    let cancelled = false
    let timer: ReturnType<typeof setTimeout> | undefined
    let pingController: AbortController | null = null
    const statusController = new AbortController()

    const checkStatus = async () => {
      try {
        const status = await fetchAuthStatus(statusController.signal)
        if (cancelled) return
        setTokenRequired(status.token_required)
        setAuthError(null)
        if (!status.authenticated) resetLoadedData()
        setAuthPhase(status.authenticated ? 'ready' : 'locked')
      } catch (e) {
        if (cancelled || isAbortError(e)) return
        if (e instanceof ApiError && e.status === 404) {
          // Server predates the auth endpoints — no access control to satisfy
          setAuthPhase('ready')
          return
        }
        setAuthError(`Could not check access status: ${errorMessage(e)}`)
        setAuthPhase('error')
      }
    }

    const ping = async () => {
      const controller = new AbortController()
      pingController = controller
      const timeout = setTimeout(() => controller.abort(), HEALTH_TIMEOUT_MS)
      let awake = false
      try {
        const res = await apiFetch('/api/health', {
          cache: 'no-store',
          signal: controller.signal,
          skipAuthCheck: true,
        })
        if (res.ok) {
          const health = await res.json()
          if (cancelled) return
          setHosted(Boolean(health.features?.hosted ?? health.hosted))
          setUploadFeatures(health.features ?? {})
        }
        // An auth rejection also proves the server is up — never keep polling on 401/403
        awake = res.ok || res.status === 401 || res.status === 403
      } catch {
        // server not yet up (or timed out) — retry
      } finally {
        clearTimeout(timeout)
      }
      if (cancelled) return
      if (awake) {
        setWakingUp(false)
        await checkStatus()
        return
      }
      setWakingUp(true)
      timer = setTimeout(ping, HEALTH_RETRY_MS)
    }

    ping()
    return () => {
      cancelled = true
      clearTimeout(timer)
      pingController?.abort()
      statusController.abort()
    }
  }, [connectAttempt, resetLoadedData])

  const retryConnect = () => {
    setAuthError(null)
    setAuthPhase('connecting')
    setConnectAttempt((n) => n + 1)
  }

  // A protected request returned 401/403 — re-check the session and show the
  // access screen if it has expired. One check at a time; never loops.
  useEffect(() => {
    if (!canConnect) return
    return observeSessionStatus(
      (status) => {
        setTokenRequired(status.token_required)
        if (!status.authenticated) {
          resetLoadedData()
          setAuthPhase('locked')
        }
      },
      (error) => { console.warn('Auth re-check failed:', error) },
    )
  }, [canConnect, resetLoadedData])

  // ---------------------------------------------------------------------------
  // Only the editor loads the complete graph. The reading start page needs its existence.
  const loadGraphSummary = useCallback(() => {
    const owner = activeWorkspaceId()
    graphLoadRef.current?.abort()
    const request = new AbortController()
    graphLoadRef.current = request
    return apiJson<{ has_nodes: boolean }>('/api/graph/summary', { workspaceId: owner, signal: request.signal, cache: 'no-store' })
      .then(summary => {
        if (request.signal.aborted || activeWorkspaceId() !== owner) return
        setHasGraphNodes(summary.has_nodes)
        setGraphError(null)
      })
      .catch(error => { if (!request.signal.aborted && !isAbortError(error)) setGraphError(errorMessage(error)) })
      .finally(() => {
        if (graphLoadRef.current === request) {
          graphLoadRef.current = null
          setIsGraphLoading(false)
        }
      })
  }, [])

  const loadSuggestions = useCallback(() => {
    suggestionsLoadRef.current?.abort()
    const controller = new AbortController()
    suggestionsLoadRef.current = controller
    return apiJson<string[]>('/api/suggestions', { signal: controller.signal })
      .then((data) => {
        if (!controller.signal.aborted) setSuggestions(Array.isArray(data) ? data : [])
      })
      .catch((err) => {
        if (!controller.signal.aborted && !isAbortError(err)) setSuggestions([])
      })
  }, [])

  const clearChat = () => {
    cancelActiveQuery()
    setMessages([])
    dispatchGraph({ type: 'reset', workspaceId: activeWorkspaceId() })
    setGraphVisit(value => value + 1)
    setGraphScope('full')
  }

  const workspace = useWorkspaceSession(canConnect, hosted, {
    leaving() {
      cancelActiveQuery()
      cancelGraphLoad()
      suggestionsLoadRef.current?.abort()
      setActiveSource(null)
    },
    changed() {
      resetLoadedData()
      resetGraphHistory()
    },
    restored(id, savedMessages) {
      dispatchGraph({ type: 'reset', workspaceId: id })
      setMessages(savedMessages)
      setMessagesLoadedFor(id)
      setHasMaterials(hasCachedMaterials())
      setIsGraphLoading(true)
      loadGraphSummary()
      loadSuggestions()
    },
  })
  const { workspaceId } = workspace
  const isReady = workspace.ready && !clearing

  useEffect(() => {
    const graphChanged = (event: Event) => {
      if (!isReady) return
      const detail = (event as CustomEvent<Partial<GraphChangedDetail> | null | undefined>).detail
      if (detail?.workspaceId && detail.workspaceId !== workspaceId) return
      if (detail?.positionOnly && detail.workspaceId === workspaceId) {
        if (detail.graph) dispatchGraph({ type: 'positions', workspaceId, nodes: detail.graph.nodes })
        return
      }
      dispatchGraph({ type: 'reset', workspaceId })
      setGraphRevision(value => value + 1)
      loadGraphSummary()
    }
    const assetsChanged = () => setHasMaterials(hasCachedMaterials())
    window.addEventListener('lumin-graph-changed', graphChanged)
    window.addEventListener('lumin-assets-updated', assetsChanged)
    return () => { window.removeEventListener('lumin-graph-changed', graphChanged); window.removeEventListener('lumin-assets-updated', assetsChanged) }
  }, [isReady, loadGraphSummary, workspaceId])

  useEffect(() => {
    if (!workspaceId || messagesLoadedFor !== workspaceId) return
    const save: Promise<unknown> = messages.length ? db.chats.put({ workspaceId, messages }) : db.chats.delete(workspaceId)
    save.catch((error) => setStorageError(errorMessage(error)))
  }, [messages, messagesLoadedFor, workspaceId])

  // ---------------------------------------------------------------------------
  // Background ingest-job polling — persisted via localStorage so it survives
  // tab closes and modal unmounts. Paused while access is not confirmed.
  // ---------------------------------------------------------------------------
  useEffect(() => {
    if (!workspaceId || !isReady) return
    const subscription = liveQuery(() => pendingIngestJobs(workspaceId)).subscribe({
      next: () => { resumeIngestJobs(workspaceId).catch((error) => setStorageError(errorMessage(error))) },
      error: (error) => setStorageError(errorMessage(error)),
    })
    return () => subscription.unsubscribe()
  }, [workspaceId, isReady, resumeIngestJobs])

  useEffect(() => {
    if (!workspaceId) return
    const subscription = liveQuery(() => db.rawFiles.where('workspaceId').equals(workspaceId).toArray()).subscribe({
      next: () => {
        preloadSources(workspaceId).then(() => {
          if (activeWorkspaceId() === workspaceId) window.dispatchEvent(new Event('lumin-assets-updated'))
        }).catch((error) => setStorageError(errorMessage(error)))
      },
      error: (error) => setStorageError(errorMessage(error)),
    })
    return () => subscription.unsubscribe()
  }, [workspaceId])

  const pollingJobId = ingestJob && !ingestJob.outcome ? ingestJob.id : null
  const notifyOtherTabs = useCallback((key: string, value: string) => {
    try { localStorage.setItem(key, value) }
    catch { setStorageError('The server saved this change. Reload other open tabs to see it there.') }
  }, [])
  const refreshCommittedIngest = useCallback((jobId: string) => {
    if (observedIngestCommits.current.has(jobId)) return
    observedIngestCommits.current.add(jobId)
    window.dispatchEvent(new Event('lumin-graph-changed'))
    loadSuggestions()
  }, [loadSuggestions])

  useEffect(() => {
    if (!pollingJobId || !isReady) return
    const pollingWorkspaceId = workspaceId
    const generation = workspaceGeneration(pollingWorkspaceId)
    const stillSelected = () => activeWorkspaceId() === pollingWorkspaceId && workspaceGeneration(pollingWorkspaceId) === generation
    const controller = new AbortController()
    let timer: ReturnType<typeof setTimeout> | undefined

    const poll = async () => {
      try {
        const res = await apiFetch(`/api/ingest/jobs/${encodeURIComponent(pollingJobId)}`, {
          signal: controller.signal,
          cache: 'no-store',
          workspaceId: pollingWorkspaceId,
        })
        if (res.status === 404) {
          // A missing job has no reliable completion outcome; keep committed originals.
          const originals = await settleIngestOriginals(pollingJobId, null, pollingWorkspaceId)
          if (!stillSelected()) return
          if (originals === 'discarded') setStorageError('This upload\'s final status is unavailable. Saved originals were not replaced. Re-upload the files to finish processing and refresh their previews.')
          await finishIngestJob(pollingWorkspaceId, pollingJobId)
          return
        }
        if (!res.ok) throw new ApiError(res.status, res.statusText)
        const job: { status: string; progress_stage?: string; error?: string | null; result?: { ingested_source_ids?: string[]; failed?: string[] } } = await res.json()
        if (controller.signal.aborted || !stillSelected()) return
        if (job.status === 'done') {
          refreshCommittedIngest(pollingJobId)
          notifyOtherTabs(ingestCommitKey(pollingWorkspaceId), pollingJobId)
          const committedSources = job.result?.ingested_source_ids
          const originals = await settleIngestOriginals(pollingJobId, committedSources, pollingWorkspaceId)
          if (!stillSelected()) return
          if (originals === 'discarded' && !Array.isArray(committedSources)) setStorageError('This server did not confirm which files were processed. Saved originals were not replaced. Update the server and re-upload the files to refresh their previews.')
          else if (originals === 'ambiguous') setStorageError('Overlapping uploads could not be matched to an exact original revision. Saved originals were kept. Re-upload those files one batch at a time to refresh their previews.')
          else if (job.result?.failed?.length) setStorageError(`Some files could not be processed: ${job.result.failed.join(', ')}. Their saved originals were kept. Re-upload those files to try again.`)
          scheduleWorkspaceSave(pollingWorkspaceId)
          const stage = job.result?.failed?.length ? 'Processing finished.' : 'Materials ready to ask about.'
          await finishIngestJob(pollingWorkspaceId, pollingJobId, { id: pollingJobId, stage, outcome: 'ready' })
        } else if (job.status === 'failed' || job.status === 'cancelled') {
          await settleIngestOriginals(pollingJobId, null, pollingWorkspaceId)
          if (!stillSelected()) return
          const reason = job.status === 'cancelled' ? 'Ingestion cancelled because the data was cleared.' : `Failed: ${job.error ?? 'unknown error'}`
          await finishIngestJob(pollingWorkspaceId, pollingJobId, { id: pollingJobId, stage: reason, outcome: 'failed' })
        } else {
          setIngestJob({ id: pollingJobId, stage: job.progress_stage || 'Processing…' })
          timer = setTimeout(poll, 3000)
        }
      } catch (err) {
        if (controller.signal.aborted || isAbortError(err)) return
        // Auth problems are handled by the access gate; polling resumes once ready again
        if (isAuthError(err)) return
        // Network hiccup — retry
        timer = setTimeout(poll, 5000)
      }
    }

    poll()
    return () => {
      controller.abort()
      clearTimeout(timer)
    }
  }, [pollingJobId, isReady, workspaceId, refreshCommittedIngest, finishIngestJob, notifyOtherTabs])

  const finishedJob = ingestJob?.outcome ? ingestJob.id : null
  useEffect(() => {
    if (!finishedJob) return
    const t = setTimeout(() => setIngestJob(null), 8000)
    return () => clearTimeout(t)
  }, [finishedJob])

  useEffect(() => {
    const handler = (e: StorageEvent) => {
      if (workspaceId !== activeWorkspaceId()) return
      if (e.key === workspaceClearedKey(workspaceId) && e.newValue) {
        invalidateWorkspaceCache(workspaceId)
        showClearedWorkspace(workspaceId)
        return
      }
      if (!isReady) return
      if (e.key === ingestJobKey(workspaceId)) {
        resumeIngestJobs(workspaceId).catch((error) => setStorageError(errorMessage(error)))
      } else if (e.key === ingestCommitKey(workspaceId) && e.newValue && localStorage.getItem(e.key) === e.newValue) {
        refreshCommittedIngest(e.newValue)
      }
    }
    window.addEventListener('storage', handler)
    return () => window.removeEventListener('storage', handler)
  }, [isReady, workspaceId, refreshCommittedIngest, resumeIngestJobs, showClearedWorkspace])

  const handleJobStarted = useCallback((jobId: string, ownerWorkspace = activeWorkspaceId()) => {
    localStorage.setItem(ingestJobKey(ownerWorkspace), jobId)
    if (ownerWorkspace === activeWorkspaceId()) setIngestJob({ id: jobId, stage: 'Queued for processing…' })
  }, [])

  const closeUpload = useCallback(() => setUploadOpen(false), [])

  const exchanges = useMemo(() => {
    const turns: Message[][] = []
    for (const message of messages) {
      if (message.role === 'user' || !turns.length) turns.push([message])
      else turns[turns.length - 1].push(message)
    }
    return turns
  }, [messages])
  const latestQuestion = messages.findLast(message => message.role === 'user')?.id
  useLayoutEffect(() => {
    const feed = feedRef.current
    const question = latestQuestion && document.getElementById(`turn-${latestQuestion}`)
    if (feed && question && sourceScroll.current === null) {
      feed.scrollTop += question.getBoundingClientRect().top - feed.getBoundingClientRect().top - 24
    }
  }, [latestQuestion])

  useLayoutEffect(() => {
    if (!activeSource && sourceScroll.current !== null) {
      if (feedRef.current) feedRef.current.scrollTop = sourceScroll.current
      const origin = sourceOrigin.current
      const target = origin?.isConnected ? origin : document.querySelector<HTMLElement>('.graph-node-inspector') ?? feedRef.current
      target?.focus({ preventScroll: true })
      sourceOrigin.current = null
      sourceScroll.current = null
    }
  }, [activeSource])

  const handleQuery = async (query: string) => {
    if (!isReady || needsProvider) return
    queryAbortRef.current?.abort()
    const controller = new AbortController()
    queryAbortRef.current = controller
    const userMsg: Message = {
      id: generateId(),
      role: 'user',
      content: query,
      timestamp: new Date(),
    }
    setMessages((prev) => [...prev, userMsg])
    setLoading(true)
    const ownerWorkspace = activeWorkspaceId()
    const answerId = generateId()
    dispatchGraph({ type: 'question', workspaceId: ownerWorkspace, answerId })

    try {
      const result = await queryWorkspace(query, { ...querySettings, signal: controller.signal })
      if (controller.signal.aborted || activeWorkspaceId() !== ownerWorkspace) return
      const assistantMsg: Message = { id: answerId, timestamp: new Date(), ...result }
      setMessages((prev) => [...prev, assistantMsg])
      dispatchGraph({ type: 'answered', workspaceId: ownerWorkspace, answerId, hops: result.hops ?? [] })
    } catch (error) {
      if (controller.signal.aborted || isAbortError(error)) return
      setMessages((prev) => [
        ...prev,
        {
          id: generateId(),
          role: 'assistant',
          content: error instanceof ApiError && [409, 422, 429, 503].includes(error.status)
            ? errorMessage(error)
            : 'Failed to get a response. Please check the backend is running.',
          timestamp: new Date(),
        },
      ])
    } finally {
      if (queryAbortRef.current === controller) {
        queryAbortRef.current = null
        setLoading(false)
      }
    }
  }

  const handleClearData = async () => {
    const ownerWorkspace = activeWorkspaceId()
    setClearDataOpen(false)
    setClearing(true)
    try {
      await withOriginalsLock(ownerWorkspace, async () => {
        await apiRequest('/api/data', { method: 'DELETE', workspaceId: ownerWorkspace })
        await clearWorkspaceData(ownerWorkspace)
        localStorage.removeItem(ingestJobKey(ownerWorkspace))
        localStorage.removeItem(ingestCommitKey(ownerWorkspace))
        notifyOtherTabs(workspaceClearedKey(ownerWorkspace), crypto.randomUUID())
      })
      if (activeWorkspaceId() !== ownerWorkspace) return
      showClearedWorkspace(ownerWorkspace)
    } catch (e) {
      setStorageError(`Clear failed: ${errorMessage(e)}`)
    } finally {
      setClearing(false)
    }
  }

  const handleDisconnect = async () => {
    try {
      await endSession()
    } catch (e) {
      setStorageError(`Disconnect failed: ${errorMessage(e)}`)
      return
    }
    resetLoadedData()
    setAuthPhase('locked')
  }

  const openGraph = (scope: GraphTab, answerId?: string) => {
    if (document.activeElement instanceof HTMLElement) graphOrigin.current = document.activeElement
    if (answerId) dispatchGraph({ type: 'select', workspaceId, answerId })
    setGraphScope(scope)
    setGraphVisit(value => value + 1)
    setFullscreen(true)
    setGraphOpen(true)
  }
  const closeGraph = () => {
    setGraphOpen(false)
    setFullscreen(false)
  }
  useLayoutEffect(() => {
    const origin = graphOrigin.current
    if (graphOpen || !origin) return
    const target = origin.isConnected ? origin : document.querySelector<HTMLButtonElement>('header button[aria-label="Graph"]')
    target?.focus({ preventScroll: true })
    graphOrigin.current = null
  }, [graphOpen])
  const graphOverlay = graphOpen && isReady && (narrowViewport || fullscreen)
  const answerIds = (answerGraph.selectedId && answerGraph.traces.get(answerGraph.selectedId)) || noHops
  const populated = hasMaterials || hasGraphNodes || suggestions.length > 0
  const composer = <QueryInput
    onSubmit={handleQuery}
    onConnect={() => setSettingsOpen(true)}
    options={querySettings}
    onOptionsChange={setQuerySettings}
    loading={loading || !isReady || needsProvider}
  />

  function renderReadingStart() {
    if (needsProvider) return <>
      <h1>Connect your AI provider</h1>
      <p>Your key stays in this tab. Connect to ask questions about your materials.</p>
      <button className="primary-action" onClick={() => setSettingsOpen(true)}>Connect AI</button>
      <ExampleGallery onSelect={setExample} />
    </>
    if (!isReady || (isGraphLoading && !populated)) {
      return <p role="status">{workspace.error ? 'Knowledge base unavailable.' : 'Opening your knowledge base…'}</p>
    }
    if (!populated && !graphError) return <>
      <h1>Start your knowledge base</h1>
      <p>Add your notes, slides or readings. Ask a question and follow the citations back to the original passages.</p>
      <button className="primary-action" onClick={() => setUploadOpen(true)}>Add your first materials</button>
      <ExampleGallery onSelect={setExample} />
    </>
    return <>
      <h1>Ask about your materials</h1>
      {composer}
      {suggestions.length > 0 && <ul className="reading-suggestions" aria-label="Suggested questions">
        {[...new Set(suggestions)].slice(0, 2).map(question => (
          <li key={question}>
            <button onClick={() => handleQuery(question)}>
              {question}
              <svg aria-hidden="true" width="14" height="14" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.4"><path d="M3.5 12.5 12 4m-7 0h7v7" /></svg>
            </button>
          </li>
        ))}
      </ul>}
    </>
  }

  return (
    <div className="lumin-shell" style={{ '--reading-scale': readingSize / 100 } as CSSProperties}>
      <div inert={graphOverlay} className="workspace-top">
        <WorkspaceToolbar
          disabled={!isReady}
          canLeaveFailedSelection={workspace.canLeaveFailedSelection && !clearing}
          readingSize={readingSize}
          onReadingSizeChange={setReadingSize}
          onSettings={() => setSettingsOpen(true)}
          onExamples={() => setExample('gallery')}
          onAddMaterials={() => needsProvider ? setSettingsOpen(true) : setUploadOpen(true)}
          onToggleGraph={() => graphOpen ? closeGraph() : openGraph('full')}
          graphOpen={graphOpen}
          onClearConversation={clearChat}
          onClearKnowledgeBase={() => setClearDataOpen(true)}
          onDisconnect={tokenRequired && isReady ? handleDisconnect : undefined}
        />
        {workspace.error && <div role="alert" className="workspace-notice">{workspace.error}<button onClick={workspace.retry}>Retry workspace restore</button></div>}
        {storageError && <div role="alert" className="workspace-notice">{storageError}<button onClick={() => setStorageError(null)}>Dismiss</button></div>}
        {graphError && <div role="alert" className="workspace-notice">Could not load the graph. {graphError}<button onClick={() => loadGraphSummary()}>Retry graph</button></div>}
        {isReady && uploadFeatures.resumable_uploads && <UploadActivity key={workspaceId} workspaceId={workspaceId}
          onJobStarted={handleJobStarted} onSettings={() => setSettingsOpen(true)} />}
        {isReady && ingestJob && <div role={ingestJob.outcome === 'failed' ? 'alert' : 'status'} className="workspace-notice">{ingestJob.stage}</div>}
      </div>

      <div className={`reading-layout${activeSource ? ' reading-layout--source' : ''}`}>
        <main className="reading-main" aria-label="Conversation" inert={graphOverlay}>
          <div className="reading-feed" ref={feedRef} tabIndex={-1}>
            {messages.length === 0 ? (
              <div className="reading-start">{renderReadingStart()}</div>
            ) : (
              <div className="reading-thread">
                {exchanges.map((turn, index) => <div className="reading-exchange" key={turn[0].id}>
                  {turn.map(message => {
                    const hops = answerGraph.traces.get(message.id)
                    return <div id={`turn-${message.id}`} key={message.id} className={`reading-turn reading-turn--${message.role}`}>
                      <MessageBubble message={message} onViewGraph={hops?.length ? () => openGraph('subgraph', message.id) : undefined} />
                    </div>
                  })}
                  {loading && index === exchanges.length - 1 && <p role="status" className="reading-status">Searching your materials…</p>}
                </div>)}
              </div>
            )}
          </div>
          {messages.length > 0 && <div className="reading-composer"><div className="reading-composer-inner">{composer}</div></div>}
        </main>

        {graphOpen && isReady && <aside aria-label="Knowledge graph" className={`graph-inspector${maximized ? ' graph-inspector--wide' : ''}${fullscreen ? ' graph-inspector--full' : ''}`}>
          <Suspense fallback={<p className="reading-status" role="status">Opening graph…</p>}>
            <WorkspaceGraph key={`${workspaceId}-${graphVisit}`} workspaceId={workspaceId} revision={graphRevision}
              scope={graphScope} onScopeChange={setGraphScope} answerIds={answerIds} readingSize={readingSize}
              active={!activeSource} maximized={maximized} fullscreen={fullscreen}
              onClose={closeGraph} onMaximize={() => setMaximized(value => !value)} onFullscreen={() => setFullscreen(value => !value)} />
          </Suspense>
        </aside>}
      </div>

      {isReady && uploadOpen && <UploadModal key={workspaceId} workspaceId={workspaceId} features={uploadFeatures} onClose={closeUpload} onJobStarted={handleJobStarted} />}
      {(authPhase === 'locked' || authPhase === 'error') && (
        <AccessGate statusError={authPhase === 'error' ? authError : null}
          onRetryStatus={retryConnect} onAuthenticated={retryConnect} />
      )}
      {settingsOpen && <SettingsModal hosted={hosted} required={needsProvider} onClose={() => setSettingsOpen(false)} />}
      {activeSource && <Suspense fallback={<div role="status" className="source-loading">Opening source…</div>}>
        <SourceViewer key={activeSource.id} chunk={activeSource} onClose={() => setActiveSource(null)} />
      </Suspense>}
      {clearDataOpen && <Modal onClose={() => setClearDataOpen(false)} labelledBy="clear-data-title" alert>
        <h2 id="clear-data-title">Clear this knowledge base?</h2>
        <p>This removes its materials, graph, original files and chats from this browser and its server cache. Export a .lumin backup first if you want to keep them.</p>
        <div className="dialog-actions"><button autoFocus onClick={() => setClearDataOpen(false)}>Cancel</button><button className="danger-action" onClick={handleClearData}>Clear knowledge base</button></div>
      </Modal>}
      {wakingUp && <div className="connection-screen" role="status">
        <BrandMark size="medium" /><h2>Waking up the server…</h2><p>The first connection can take up to a minute.</p>
        <button className="secondary-action" onClick={() => setExample('gallery')}>Explore examples</button>
      </div>}
      {example && <ExampleBrowser selection={example} onSelect={setExample} onClose={() => setExample(null)} />}
    </div>
  )
}
