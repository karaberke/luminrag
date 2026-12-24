import { activeWorkspaceId, cachedAssetUrl, initializeStorage, workspaceGeneration } from '../storage/db'
import { catalogNeedsKey, llmHeaders, loadLlmSettings, type AnswerModel } from './settings'

/**
 * Centralised backend access.
 *
 * Fetch and XHR upload requests share one transport so that the
 * base URL, workspace capability, provider credentials, cache hydration and
 * 401/403 handling live in one place. Provider OAuth uses its own public API.
 */

/** Backend origin (empty string = same origin, served via the Vite/nginx proxy). */
export const API_BASE: string = (import.meta.env.VITE_API_URL ?? '').replace(/\/+$/, '')

/** Join a backend path onto API_BASE exactly once. */
export function apiUrl(path: string): string {
  return `${API_BASE}/${path.replace(/^\/+/, '')}`
}

/**
 * Resolve an asset path returned by the backend (e.g. an illustration).
 * Browser assets resolve to known Blob URLs. Remote illustrations are limited
 * to the configured backend so imported content cannot create tracking images.
 */
export function resolveAssetUrl(path: string | null | undefined, nodeId?: string): string | null {
  const trimmed = path?.trim()
  if (!trimmed) return null
  const cached = cachedAssetUrl(trimmed)
  if (cached) return cached
  if (trimmed.startsWith('assets/slides/') && nodeId?.startsWith('content:pptx:')) {
    return apiUrl(`/api/source/presentation-preview/${encodeURIComponent(nodeId)}`)
  }
  if (/^https?:\/\//i.test(trimmed)) {
    const origin = typeof window === 'undefined' ? 'http://localhost' : window.location.origin
    const backend = new URL(`${API_BASE}/`, origin)
    const candidate = new URL(trimmed)
    if (candidate.origin !== backend.origin || !candidate.pathname.startsWith('/static/')) return null
    return trimmed
  }
  return apiUrl(trimmed)
}

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

export class ApiError extends Error {
  readonly status: number
  readonly detail: string

  readonly code?: string

  constructor(status: number, detail: string, code?: string) {
    super(detail ? `${detail} (HTTP ${status})` : `Request failed (HTTP ${status})`)
    this.name = 'ApiError'
    this.status = status
    this.detail = detail
    this.code = code
  }

  get workspaceNotLoaded(): boolean {
    return this.status === 409 && this.code === 'workspace_not_loaded'
  }
}

export function isAbortError(e: unknown): boolean {
  return e instanceof DOMException && e.name === 'AbortError'
}

export function isAuthError(e: unknown): boolean {
  return e instanceof ApiError && (e.status === 401 || e.status === 403)
}

export function errorMessage(e: unknown): string {
  return e instanceof Error ? e.message : String(e)
}

/** Preserve both FastAPI's human-readable detail and the workspace protocol code. */
async function readApiError(res: Response): Promise<ApiError> {
  const text = await res.text().catch(() => '')
  let detail = text.trim() || res.statusText
  let code: string | undefined
  try {
    const body = JSON.parse(text)
    if (typeof body?.detail === 'string') detail = body.detail
    else if (typeof body?.detail?.message === 'string') detail = body.detail.message
    else if (Array.isArray(body?.detail)) detail = body.detail.map((item: { msg?: unknown }) => String(item?.msg ?? item)).join('; ')
    const reported = body?.code ?? body?.detail?.code
    if (typeof reported === 'string') code = reported
    // Older servers sent just this JSON detail. An explicit conflict code always takes precedence.
    else if (body?.detail === 'Restore this knowledge base from your browser.' && !Object.hasOwn(body, 'code')) code = 'workspace_not_loaded'
  } catch {
    // A proxy may return plain text.
  }
  return new ApiError(res.status, detail, code)
}

export async function readErrorDetail(res: Response): Promise<string> {
  return (await readApiError(res)).detail
}

// ---------------------------------------------------------------------------
// Auth-required notifications
// ---------------------------------------------------------------------------

type AuthListener = () => void
const authListeners = new Set<AuthListener>()
const LLM_ROUTES = new Set(['/api/query', '/api/ingest'])
const LOOPBACK_HOSTS = new Set(['localhost', '127.0.0.1', '[::1]'])
export function isLlmRoute(path: string): boolean {
  const route = path.split('?')[0]
  return LLM_ROUTES.has(route) || /^\/api\/ingest\/uploads\/[0-9a-f-]{36}\/complete$/.test(route)
}

/** Subscribe to 401/403 responses from protected endpoints. Returns an unsubscribe function. */
export function onAuthRequired(listener: AuthListener): () => void {
  authListeners.add(listener)
  return () => { authListeners.delete(listener) }
}

// ---------------------------------------------------------------------------
// Fetch helpers
// ---------------------------------------------------------------------------

export interface ApiFetchOptions extends Omit<RequestInit, 'credentials'> {
  /** JSON request body; sets Content-Type automatically. */
  json?: unknown
  answerModel?: AnswerModel
  /** Don't broadcast 401/403 to auth listeners (used by the auth endpoints themselves). */
  skipAuthCheck?: boolean
  /** Internal: avoid recursive hydrate during status, import and export. */
  skipHydrate?: boolean
  /** Recheck an upload's approved connection after async setup and hydration. */
  assertLlmConnection?: () => void
  workspaceId?: string
}

type Hydrator = (workspaceId: string) => Promise<void>
let hydrateWorkspace: Hydrator | undefined
export function registerHydrator(hydrator: Hydrator): void { hydrateWorkspace = hydrator }

/** Every secret uses the same transport policy, including the shared server login token. */
export function assertSecureCredentialTransport(path: string): void {
  if (typeof window === 'undefined') return
  if (!window.isSecureContext && !LOOPBACK_HOSTS.has(window.location.hostname)) throw new Error('Open LuminRAG over HTTPS before sending credentials.')
  const target = new URL(apiUrl(path), window.location.origin)
  if (target.protocol !== 'https:' && !(target.protocol === 'http:' && LOOPBACK_HOSTS.has(target.hostname))) throw new Error('The server must use HTTPS before it can receive credentials.')
  if (target.username || target.password) throw new Error('The server address must not contain credentials.')
}

/** fetch() against the backend with cookie credentials. Resolves for any HTTP status. */
export async function apiFetch(path: string, options: ApiFetchOptions = {}): Promise<Response> {
  return sendApiRequest(path, options, (url, init) => fetch(url, init))
}

export function apiUploadPart(path: string, options: ApiFetchOptions & { body: Blob }, onProgress: (bytes: number) => void): Promise<Response> {
  if (!/^\/api\/ingest\/uploads\/[0-9a-f-]{36}\/files\/\d+$/.test(path)) throw new Error('Invalid upload part URL.')
  const { body } = options
  return sendApiRequest(path, { ...options, method: 'PATCH' }, (url, init) => new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest()
    const signal = init.signal
    const abort = () => xhr.abort()
    signal?.throwIfAborted()
    xhr.upload.onprogress = event => onProgress(Math.min(event.loaded, body.size))
    xhr.open('PATCH', url)
    xhr.withCredentials = true
    xhr.timeout = 300_000
    new Headers(init.headers).forEach((value, name) => xhr.setRequestHeader(name, value))
    xhr.onload = () => {
      const headers = new Headers()
      for (const line of xhr.getAllResponseHeaders().trim().split(/\r?\n/)) {
        const colon = line.indexOf(':')
        if (colon > 0) headers.append(line.slice(0, colon), line.slice(colon + 1).trim())
      }
      resolve(new Response(xhr.responseText || null, { status: xhr.status, statusText: xhr.statusText, headers }))
    }
    xhr.onabort = () => reject(new DOMException('Upload interrupted', 'AbortError'))
    xhr.onerror = () => reject(new TypeError('Upload connection interrupted'))
    xhr.ontimeout = () => reject(new TypeError('Upload request timed out'))
    xhr.onloadend = () => signal?.removeEventListener('abort', abort)
    signal?.addEventListener('abort', abort, { once: true })
    xhr.send(body)
  }))
}

async function sendApiRequest(path: string, options: ApiFetchOptions, send: (url: string, init: RequestInit) => Promise<Response>): Promise<Response> {
  const requestedWorkspace = options.workspaceId ?? activeWorkspaceId()
  const requestedGeneration = requestedWorkspace ? workspaceGeneration(requestedWorkspace) : undefined
  if (typeof indexedDB !== 'undefined') await Promise.all([initializeStorage(), loadLlmSettings()])
  const { json, skipAuthCheck = false, skipHydrate = false, workspaceId = requestedWorkspace || activeWorkspaceId(), headers, assertLlmConnection, answerModel, ...init } = options
  const finalHeaders = new Headers(headers)
  if (workspaceId) finalHeaders.set('X-Workspace-Id', workspaceId)
  // Catalog requests use only the explicitly selected provider and its draft key.
  if (path !== '/api/llm/models') finalHeaders.delete('X-LLM-Provider')
  if (!catalogNeedsKey(finalHeaders.get('X-LLM-Provider'))) finalHeaders.delete('X-LLM-Key')
  finalHeaders.delete('X-LLM-Model-Fast')
  finalHeaders.delete('X-LLM-Model-Smart')
  if (isLlmRoute(path)) for (const [key, value] of Object.entries(llmHeaders())) finalHeaders.set(key, value)
  if (answerModel && path === '/api/query' && init.method === 'POST') {
    if (finalHeaders.get('X-LLM-Provider') !== answerModel.provider) {
      throw new ApiError(409, 'Your AI connection changed. Choose a model and try again.')
    }
    finalHeaders.set('X-LLM-Model-Smart', answerModel.id)
  }
  const sessionLogin = path.split('?')[0] === '/api/auth/session' && init.method?.toUpperCase() === 'POST'
  if (finalHeaders.has('X-LLM-Key') || sessionLogin) {
    assertSecureCredentialTransport(path)
    init.redirect = 'error'
  }
  if (json !== undefined) {
    finalHeaders.set('Content-Type', 'application/json')
    init.body = JSON.stringify(json)
  }
  const generation = requestedGeneration ?? workspaceGeneration(workspaceId)
  const assertCurrent = () => {
    if (init.signal?.aborted || workspaceGeneration(workspaceId) !== generation) throw new DOMException('Workspace changed', 'AbortError')
    assertLlmConnection?.()
  }
  assertCurrent()
  const request = () => send(apiUrl(path), { ...init, headers: finalHeaders, credentials: 'include' })
  let res = await request()
  if (res.status === 409 && !skipHydrate && hydrateWorkspace) {
    if ((await readApiError(res.clone())).workspaceNotLoaded) {
      assertCurrent()
      await hydrateWorkspace(workspaceId)
      assertCurrent()
      res = await request()
    }
  }
  const route = path.split('?')[0]
  const isUploadTransfer = route === '/api/ingest/uploads' || route.startsWith('/api/ingest/uploads/')
  const writesWorkspace = ['POST', 'PATCH', 'DELETE', 'PUT'].includes(init.method ?? '') && route !== '/api/graph/explore' && !isUploadTransfer
  if (res.ok && writesWorkspace && !skipHydrate && typeof window !== 'undefined') {
    window.dispatchEvent(new CustomEvent('lumin-workspace-mutated', { detail: workspaceId }))
  }
  if (!skipAuthCheck && (res.status === 401 || res.status === 403)) {
    authListeners.forEach((listener) => listener())
  }
  return res
}

/** apiFetch + throw ApiError on non-2xx. */
export async function apiRequest(path: string, options: ApiFetchOptions = {}): Promise<Response> {
  const res = await apiFetch(path, options)
  if (!res.ok) throw await readApiError(res)
  return res
}

/** apiFetch + throw ApiError on non-2xx + parse JSON body. */
export async function apiJson<T>(path: string, options: ApiFetchOptions = {}): Promise<T> {
  const res = await apiRequest(path, options)
  return res.json() as Promise<T>
}
