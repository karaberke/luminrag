import BrandMark from './components/BrandMark'
import { lazy, Suspense, useCallback, useEffect, useLayoutEffect, useMemo, useReducer, useRef, useState, useSyncExternalStore } from 'react'
import { liveQuery } from 'dexie'
import type { EvidenceChunk, GraphChangedDetail, GraphData, GraphNode, Message, NodeType } from './types'
import MessageBubble from './components/MessageBubble'
import QueryInput from './components/QueryInput'
import NodeDetailPanel from './components/NodeDetailPanel'
import UploadModal from './components/UploadModal'
import Modal from './components/Modal'
import AccessGate from './components/AccessGate'
import SettingsModal from './components/SettingsModal'
import WorkspaceToolbar from './components/WorkspaceToolbar'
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
import { evidenceForNode, type GraphTab, type NodeEvidenceState } from './utils/graph'
import { emptyAnswerGraph, reduceAnswerGraph, visibleAnswerGraph } from './utils/answerGraph'
import { activeWorkspaceId, clearWorkspaceData, db, hasCachedMaterials, invalidateWorkspaceCache, pendingIngestJobs, preloadSources, settleIngestOriginals, withOriginalsLock, workspaceGeneration } from './storage/db'
import { scheduleWorkspaceSave } from './utils/workspaces'
import { finishOpenRouterConnection, getLlmSettings, loadLlmSettings } from './utils/settings'
import { applyGraphOps, resetGraphHistory } from './components/graph/useGraphStore'
import { DEFAULT_QUERY_SETTINGS, queryWorkspace, type QuerySettings } from './utils/query'
import { ASSOCIATION_VERSION, normalizeGraphConnections } from './utils/connections'

const GraphPanel = lazy(() => import('./components/GraphPanel'))
const SourceViewer = lazy(() => import('./components/source/SourceViewer'))

/** connecting: waking server / checking status · locked: access key needed · error: status check failed */
type AuthPhase = 'connecting' | 'locked' | 'error' | 'ready'

interface IngestJobState {
  id: string
  stage: string
  failed?: boolean
}

interface AddNodePayload {
  name: string
  node_type: NodeType
  body?: string
  x?: number
  y?: number
  summary?: string
  scope?: 'broad' | 'narrow'
  content_type?: string
  summary_beginner?: string
  summary_intermediate?: string
  summary_expert?: string
  parent_topic_keys?: string[]
  parent_subtopic_keys?: string[]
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
  const [settingsOpen, setSettingsOpen] = useState(false)
  const [activeSource, setActiveSource] = useState<EvidenceChunk | null>(null)
  const [providerReady, setProviderReady] = useState(false)
  const [storageError, setStorageError] = useState<string | null>(null)
  const [answerGraph, dispatchGraph] = useReducer(reduceAnswerGraph, activeWorkspaceId(), emptyAnswerGraph)
  const graph = useMemo(() => visibleAnswerGraph(answerGraph), [answerGraph])
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(null)
  const [evidenceVersion, setEvidenceVersion] = useState(0)
  const [evidenceState, setEvidenceState] = useState<NodeEvidenceState | null>(null)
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
  const [editMode, setEditMode] = useState(false)
  const [suggestions, setSuggestions] = useState<string[]>([])
  const [ingestJob, setIngestJob] = useState<IngestJobState | null>(() => {
    const id = localStorage.getItem(ingestJobKey())
    return id ? { id, stage: 'Connecting…' } : null
  })
  const feedRef = useRef<HTMLDivElement>(null)
  const sourceScroll = useRef<number | null>(null)
  const sourceOrigin = useRef<HTMLElement | null>(null)
  const graphOrigin = useRef<HTMLElement | null>(null)
  const historyAssociationVersion = useRef<number | undefined>(ASSOCIATION_VERSION)
  const nodeDetailRef = useRef<HTMLDivElement>(null)
  const graphLoadRef = useRef<AbortController | null>(null)
  const suggestionsLoadRef = useRef<AbortController | null>(null)
  const queryAbortRef = useRef<AbortController | null>(null)
  const observedIngestCommits = useRef(new Set<string>())
  const canConnect = authPhase === 'ready' && (!hosted || providerReady)

  const resumeIngestJobs = useCallback(async (ownerWorkspace: string, failure?: IngestJobState) => {
    const pending = await pendingIngestJobs(ownerWorkspace)
    const legacy = localStorage.getItem(ingestJobKey(ownerWorkspace))
    if (activeWorkspaceId() !== ownerWorkspace) return
    setIngestJob((current) => {
      if (current && !current.failed && (pending.includes(current.id) || current.id === legacy)) return current
      const next = pending[0] ?? legacy
      if (next) return { id: next, stage: 'Connecting…' }
      return failure ?? (current?.failed ? current : null)
    })
  }, [])

  const finishIngestJob = useCallback(async (ownerWorkspace: string, jobId: string, failure?: IngestJobState) => {
    const key = ingestJobKey(ownerWorkspace)
    if (localStorage.getItem(key) === jobId) localStorage.removeItem(key)
    await resumeIngestJobs(ownerWorkspace, failure)
  }, [resumeIngestJobs])

  useEffect(() => {
    let disposed = false
    loadLlmSettings().then(() => finishOpenRouterConnection()).then(() => {
      if (!disposed) setProviderReady(!!getLlmSettings().key)
    }).catch((error) => { if (!disposed) { setStorageError(errorMessage(error)); setSettingsOpen(true) } })
    const settings = () => { setProviderReady(!!getLlmSettings().key) }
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
    setEvidenceState(null)
    setEditMode(false)
    setMessagesLoadedFor(null)
    setMessages([])
    dispatchGraph({ type: 'reset', workspaceId: activeWorkspaceId() })
    setSelectedNodeId(null)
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
        if (res.ok) { const health = await res.json(); setHosted(Boolean(health.features?.hosted ?? health.hosted)) }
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
  // Graph + suggestions. Each load supersedes (aborts) the previous one so a
  // slow, stale response can never overwrite a newer graph or a clear.
  // ---------------------------------------------------------------------------
  const loadGraph = useCallback((edit?: Partial<GraphChangedDetail> | null) => {
    const ownerWorkspace = activeWorkspaceId()
    dispatchGraph({ type: 'refresh', workspaceId: ownerWorkspace, edit })
    graphLoadRef.current?.abort()
    const controller = new AbortController()
    graphLoadRef.current = controller
    return apiJson<GraphData>('/api/graph', { signal: controller.signal, cache: 'no-store', workspaceId: ownerWorkspace })
      .then(async (data) => {
        const normalized = await normalizeGraphConnections(data)
        if (controller.signal.aborted || activeWorkspaceId() !== ownerWorkspace) return
        // Old inverse operations can refer to removed parallel edge identities.
        if (historyAssociationVersion.current !== normalized.association_version) resetGraphHistory()
        historyAssociationVersion.current = normalized.association_version
        setGraphError(null)
        dispatchGraph({ type: 'loaded', workspaceId: ownerWorkspace, graph: normalized })
        setSelectedNodeId((id) => id && normalized.nodes.some((node) => node.id === id) ? id : null)
        if (!edit?.positionOnly || edit.workspaceId !== ownerWorkspace) setEvidenceVersion(version => version + 1)
        return true
      })
      .catch((err) => {
        if (!controller.signal.aborted && !isAbortError(err)) {
          setGraphError(errorMessage(err))
        }
        return false
      })
      .finally(() => {
        if (graphLoadRef.current === controller) {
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
    dispatchGraph({ type: 'clearChat' })
    setGraphScope('full')
    setSelectedNodeId(null)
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
      setMessages(savedMessages)
      setMessagesLoadedFor(id)
      setHasMaterials(hasCachedMaterials())
      setIsGraphLoading(true)
      loadGraph()
      loadSuggestions()
    },
  })
  const { workspaceId } = workspace
  const isReady = workspace.ready && !clearing

  useEffect(() => {
    const graphChanged = (event: Event) => {
      if (!isReady) return
      const detail = (event as CustomEvent<Partial<GraphChangedDetail> | null | undefined>).detail
      loadGraph(detail)
    }
    const assetsChanged = () => {
      setHasMaterials(hasCachedMaterials())
      setEvidenceVersion((version) => version + 1)
    }
    window.addEventListener('lumin-graph-changed', graphChanged)
    window.addEventListener('lumin-assets-updated', assetsChanged)
    return () => { window.removeEventListener('lumin-graph-changed', graphChanged); window.removeEventListener('lumin-assets-updated', assetsChanged) }
  }, [isReady, loadGraph])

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

  const pollingJobId = ingestJob && !ingestJob.failed ? ingestJob.id : null
  const notifyOtherTabs = useCallback((key: string, value: string) => {
    try { localStorage.setItem(key, value) }
    catch { setStorageError('The server saved this change. Reload other open tabs to see it there.') }
  }, [])
  const refreshCommittedIngest = useCallback((jobId: string) => {
    if (observedIngestCommits.current.has(jobId)) return
    observedIngestCommits.current.add(jobId)
    loadGraph()
    loadSuggestions()
  }, [loadGraph, loadSuggestions])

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
          await finishIngestJob(pollingWorkspaceId, pollingJobId)
        } else if (job.status === 'failed' || job.status === 'cancelled') {
          await settleIngestOriginals(pollingJobId, null, pollingWorkspaceId)
          if (!stillSelected()) return
          const reason = job.status === 'cancelled' ? 'Ingestion cancelled because the data was cleared.' : `Failed: ${job.error ?? 'unknown error'}`
          await finishIngestJob(pollingWorkspaceId, pollingJobId, { id: pollingJobId, stage: reason, failed: true })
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

  // Hide a failed-job notice after a few seconds
  const ingestFailed = ingestJob?.failed ?? false
  useEffect(() => {
    if (!ingestFailed) return
    const t = setTimeout(() => setIngestJob(null), 8000)
    return () => clearTimeout(t)
  }, [ingestFailed])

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
    if (ownerWorkspace === activeWorkspaceId()) setIngestJob({ id: jobId, stage: 'Queued…' })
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
      const target = origin?.isConnected ? origin : nodeDetailRef.current ?? feedRef.current
      target?.focus({ preventScroll: true })
      sourceOrigin.current = null
      sourceScroll.current = null
    }
  }, [activeSource])

  // ---------------------------------------------------------------------------
  // Selection — only the id is stored; the node itself is always read from the
  // latest graph so edits are reflected immediately.
  // ---------------------------------------------------------------------------
  const selectedNode = useMemo(
    () => (selectedNodeId ? graph.nodes.find((n) => n.id === selectedNodeId) ?? null : null),
    [graph.nodes, selectedNodeId],
  )

  const handleNodeClick = (node: GraphNode) => {
    setSelectedNodeId((prev) => (prev === node.id ? null : node.id))
  }

  // Fetch the rich detail (including the evidence trail joined from SQLite)
  // whenever the selected node changes or is edited.
  useEffect(() => {
    if (!selectedNodeId || !isReady) return
    const controller = new AbortController()
    const settle = (evidence: EvidenceChunk[]) =>
      setEvidenceState({ nodeId: selectedNodeId, version: evidenceVersion, evidence })
    apiJson<{ evidence?: EvidenceChunk[] }>(`/api/graph/node/${encodeURIComponent(selectedNodeId)}`, {
      signal: controller.signal,
    })
      .then((data) => {
        if (!controller.signal.aborted) settle(data.evidence ?? [])
      })
      .catch((err) => {
        if (!controller.signal.aborted && !isAbortError(err)) settle([])
      })
    return () => controller.abort()
  }, [selectedNodeId, evidenceVersion, isReady])

  const selectedNodeEvidence = evidenceForNode(evidenceState, selectedNodeId, evidenceVersion)
  const selectedNodeLoading =
    selectedNodeId !== null &&
    (!evidenceState || evidenceState.nodeId !== selectedNodeId || evidenceState.version !== evidenceVersion)

  const handleQuery = async (query: string) => {
    if (!isReady) return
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

  // ---------------------------------------------------------------------------
  // Graph edit handlers
  // ---------------------------------------------------------------------------

  const handleAddNode = async (payload: AddNodePayload) => {
    if (!isReady) return
    try { await applyGraphOps([{ op: 'add_node', node: { ...payload, id: crypto.randomUUID() } }]) }
    catch (error) { setStorageError(errorMessage(error)) }
  }

  const handleDeleteNode = async (id: string) => {
    if (!isReady) return
    try { await applyGraphOps([{ op: 'delete_node', id }]); setSelectedNodeId(null) }
    catch (error) { setStorageError(errorMessage(error)) }
  }

  const handleUpdateNode = async (id: string, updates: Record<string, unknown>) => {
    if (!isReady) return
    const ownerWorkspace = activeWorkspaceId()
    const generation = workspaceGeneration(ownerWorkspace)
    await applyGraphOps([{ op: 'update_node', id, updates }])
    if (ownerWorkspace !== activeWorkspaceId() || generation !== workspaceGeneration(ownerWorkspace)) return
    dispatchGraph({ type: 'patchNode', workspaceId: ownerWorkspace, nodeId: id, updates })
    setEvidenceVersion((version) => version + 1)
  }

  const handleConnectNodes = async (source: string, target: string, relation: string) => {
    if (!isReady) return
    try { await applyGraphOps([{ op: 'add_edge', edge: { source, target, relation } }]) }
    catch (error) { setStorageError(errorMessage(error)) }
  }

  const handleDeleteEdge = async (source: string, relation: string, target: string) => {
    if (!isReady) return
    try { await applyGraphOps([{ op: 'delete_edge', source, relation, target }]) }
    catch (error) { setStorageError(errorMessage(error)) }
  }

  const openGraph = (scope: GraphTab, answerId?: string) => {
    if (document.activeElement instanceof HTMLElement) graphOrigin.current = document.activeElement
    if (answerId) dispatchGraph({ type: 'select', workspaceId, answerId })
    setSelectedNodeId(null)
    setGraphScope(scope)
    setGraphOpen(true)
  }
  const closeGraph = () => {
    setGraphOpen(false)
    setFullscreen(false)
    setEditMode(false)
  }
  useLayoutEffect(() => {
    const origin = graphOrigin.current
    if (graphOpen || !origin) return
    const target = origin.isConnected ? origin : document.querySelector<HTMLButtonElement>('header button[aria-label="Graph"]')
    target?.focus({ preventScroll: true })
    graphOrigin.current = null
  }, [graphOpen])
  const graphOverlay = graphOpen && (narrowViewport || fullscreen)
  const graphIds = useMemo(() => new Set(answerGraph.base?.nodes.map(node => node.id)), [answerGraph.base])
  const needsProvider = hosted && !providerReady && authPhase === 'ready'
  const populated = hasMaterials || graphIds.size > 0 || suggestions.length > 0
  const composer = <QueryInput
    onSubmit={handleQuery}
    options={querySettings}
    onOptionsChange={setQuerySettings}
    loading={loading || !isReady}
  />

  function renderReadingStart() {
    if (needsProvider) return <>
      <h1>Connect your AI provider</h1>
      <p>Your key stays in this tab. Connect to ask questions about your materials.</p>
      <button className="primary-action" onClick={() => setSettingsOpen(true)}>Connect AI</button>
    </>
    if (!isReady || (isGraphLoading && !populated)) {
      return <p role="status">{workspace.error ? 'Knowledge base unavailable.' : 'Opening your knowledge base…'}</p>
    }
    if (!populated && !graphError) return <>
      <h1>Start your knowledge base</h1>
      <p>Add your notes, slides or readings. Ask a question and follow the citations back to the original passages.</p>
      <button className="primary-action" onClick={() => setUploadOpen(true)}>Add your first materials</button>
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
    <div className="lumin-shell">
      <div inert={graphOverlay} className="workspace-top">
        <WorkspaceToolbar
          disabled={!isReady}
          canLeaveFailedSelection={workspace.canLeaveFailedSelection && !clearing}
          onSettings={() => setSettingsOpen(true)}
          onAddMaterials={() => setUploadOpen(true)}
          onToggleGraph={() => graphOpen ? closeGraph() : openGraph('full')}
          graphOpen={graphOpen}
          onClearConversation={clearChat}
          onClearKnowledgeBase={() => setClearDataOpen(true)}
          onDisconnect={tokenRequired && isReady ? handleDisconnect : undefined}
        />
        {workspace.error && <div role="alert" className="workspace-notice">{workspace.error}<button onClick={workspace.retry}>Retry workspace restore</button></div>}
        {storageError && <div role="alert" className="workspace-notice">{storageError}<button onClick={() => setStorageError(null)}>Dismiss</button></div>}
        {graphError && <div role="alert" className="workspace-notice">Could not load the graph. {graphError}<button onClick={() => loadGraph()}>Retry graph</button></div>}
        {ingestJob && <div role={ingestJob.failed ? 'alert' : 'status'} className="workspace-notice">{ingestJob.stage}</div>}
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
                      <MessageBubble message={message} onViewGraph={hops?.some(id => graphIds.has(id)) ? () => openGraph('subgraph', message.id) : undefined} />
                    </div>
                  })}
                  {loading && index === exchanges.length - 1 && <p role="status" className="reading-status">Searching your materials…</p>}
                </div>)}
              </div>
            )}
          </div>
          {messages.length > 0 && <div className="reading-composer"><div className="reading-composer-inner">{composer}</div></div>}
        </main>

        {graphOpen && <aside aria-label="Knowledge graph" className={`graph-inspector${maximized ? ' graph-inspector--wide' : ''}${fullscreen ? ' graph-inspector--full' : ''}`}>
          {isGraphLoading && <p className="reading-status" role="status">Loading graph…</p>}
          <Suspense fallback={<p className="reading-status" role="status">Opening graph…</p>}>
            <GraphPanel
              key={workspaceId}
              graph={graph}
              scope={graphScope}
              onScopeChange={scope => {
                setGraphScope(scope)
                if (scope === 'subgraph' && !selectedNode?.highlighted) setSelectedNodeId(null)
              }}
              onClose={closeGraph}
              onNodeClick={handleNodeClick}
              selectedNodeId={selectedNode?.id ?? null}
              active={!activeSource}
              maximized={maximized}
              onMaximize={() => setMaximized(value => !value)}
              fullscreen={fullscreen}
              onFullscreen={() => setFullscreen(value => !value)}
              editMode={editMode && isReady}
              onEditModeChange={setEditMode}
              onAddNode={handleAddNode}
              onConnectNodes={handleConnectNodes}
              onViewDetails={id => {
                setSelectedNodeId(id)
                window.requestAnimationFrame(() => nodeDetailRef.current?.focus({ preventScroll: true }))
              }}
            />
          </Suspense>
          {selectedNode && <div ref={nodeDetailRef} className="graph-node-inspector" tabIndex={-1} aria-label={selectedNode.name}>
            <NodeDetailPanel
              key={selectedNode.id}
              node={selectedNode}
              edges={graph.edges}
              allNodes={graph.nodes}
              evidence={selectedNodeEvidence}
              evidenceLoading={selectedNodeLoading}
              onClose={() => setSelectedNodeId(null)}
              editMode={editMode && isReady}
              onDeleteNode={handleDeleteNode}
              onDeleteEdge={handleDeleteEdge}
              onUpdateNode={handleUpdateNode}
            />
          </div>}
        </aside>}
      </div>

      {uploadOpen && <UploadModal onClose={closeUpload} onJobStarted={handleJobStarted} />}
      {(authPhase === 'locked' || authPhase === 'error') && (
        <AccessGate statusError={authPhase === 'error' ? authError : null}
          onRetryStatus={retryConnect} onAuthenticated={() => setAuthPhase('ready')} />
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
      </div>}
    </div>
  )
}
