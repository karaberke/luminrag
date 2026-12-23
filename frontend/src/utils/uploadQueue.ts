import { liveQuery } from 'dexie'
import { activeWorkspaceId, stageOriginals, withOriginalsLock, workspaceGeneration } from '../storage/db'
import { canTransfer, changeJournal, forgetTransfer, readJournal, type UploadJournal, type UploadPhase } from '../storage/uploadJournal'
import { apiFetch, errorMessage } from './api'
import { getLlmConnectionId, getLlmSettings, loadLlmSettings } from './settings'
import { DEFAULT_PART, sendTransfer, UPLOADS_PATH } from './uploadTransfer'

export interface UploadProgress {
  id: string
  workspaceId: string
  phase: UploadPhase
  name: string
  confirmed: number
  total: number
  inFlight?: number
  message?: string
  canPause: boolean
  canCancel: boolean
  needsConfirmation?: boolean
  needsProvider?: boolean
}

export async function startUpload(workspaceId: string, entries: { file: File; slides: boolean }[], chunkBytes = DEFAULT_PART) {
  if (!entries.length || entries.some(({ file }) => !file.size)) throw new Error('Choose files that contain data.')
  const visit = workspaceGeneration(workspaceId)
  await loadLlmSettings()
  const { provider, fastModel, smartModel, key } = getLlmSettings()
  const connectionId = getLlmConnectionId()
  const id = crypto.randomUUID()
  await withOriginalsLock(workspaceId, async () => {
    if (activeWorkspaceId() !== workspaceId || workspaceGeneration(workspaceId) !== visit) throw new Error('The knowledge base changed. Select the files again.')
    await stageOriginals(entries.map(entry => entry.file), workspaceId, {
      id,
      files: entries.map(({ file, slides }) => ({ name: file.name, size: file.size, type: file.type, slides })),
      offsets: entries.map(() => 0), chunkBytes: Number.isSafeInteger(chunkBytes) && chunkBytes > 0 ? Math.min(DEFAULT_PART, chunkBytes) : DEFAULT_PART,
      phase: 'uploading', committing: false, provider: { provider, fastModel, smartModel, usedKey: !!key, connectionId },
    })
  }, true)
}

export async function pauseUpload(workspaceId: string, expectedId?: string) {
  const row = await readJournal(workspaceId)
  if (row && (!expectedId || row.id === expectedId)) {
    await changeJournal(workspaceId, row.id, j => canTransfer(j) && !j.committing ? { ...j, phase: 'paused', message: undefined } : undefined)
  }
}

export async function resumeUpload(workspaceId: string, expectedId?: string) {
  const connectionId = getLlmConnectionId()
  const row = await readJournal(workspaceId)
  if (row && (!expectedId || row.id === expectedId)) {
    await changeJournal(workspaceId, row.id, j => {
      if (canTransfer(j)) return
      // Only a Resume after the connection prompt approves a different account.
      const provider = j.needsProvider && j.provider.usedKey ? { ...j.provider, connectionId } : j.provider
      return { ...j, provider, phase: 'uploading', message: undefined, needsProvider: false }
    })
  }
}

export async function cancelUpload(workspaceId: string, expectedId?: string, allowUnresolved = false) {
  const row = await readJournal(workspaceId)
  if (!row || (expectedId && row.id !== expectedId)) return
  const canDeleteSession = await forgetTransfer(row, allowUnresolved)
  if (!canDeleteSession) return
  // The session expires on the server even if this cancellation happens offline.
  if (navigator.onLine !== false && workspaceId === activeWorkspaceId()) {
    void apiFetch(`${UPLOADS_PATH}/${row.id}`, { workspaceId, method: 'DELETE', skipHydrate: true, skipAuthCheck: true, signal: AbortSignal.timeout(5000) }).catch(() => {})
  }
}

/** The mount owns the runner. Other tabs observe its small metadata record while waiting for the transfer lock. */
export function observeUploads(workspaceId: string, callbacks: {
  onChange: (progress: UploadProgress | null) => void
  onJobStarted: (jobId: string, workspaceId: string) => void
}) {
  if (typeof indexedDB === 'undefined') {
    callbacks.onChange(null)
    return () => {}
  }
  let mounted = true
  let current: UploadJournal | undefined
  let running: { id: string; controller: AbortController } | undefined

  function publish(inFlight = 0) {
    if (!mounted) return
    if (!current) { callbacks.onChange(null); return }
    const index = current.files.findIndex((file, i) => current!.offsets[i] < file.size)
    const phase = navigator.onLine === false && canTransfer(current) ? 'offline' : current.phase
    callbacks.onChange({ id: current.id, workspaceId, phase, name: current.files[index === -1 ? current.files.length - 1 : index].name,
      total: current.files.reduce((n, file) => n + file.size, 0), confirmed: current.offsets.reduce((n, offset) => n + offset, 0), inFlight,
      message: current.message, needsProvider: current.needsProvider,
      canPause: !current.committing && canTransfer(current),
      canCancel: !current.committing || current.phase === 'error' || current.phase === 'paused',
      needsConfirmation: current.committing && (current.phase === 'error' || current.phase === 'paused'),
    })
  }
  function reconcile() {
    publish()
    const request = current
    if (!mounted || !request || !canTransfer(request) || navigator.onLine === false || workspaceId !== activeWorkspaceId()) {
      running?.controller.abort()
      return
    }
    if (running) { if (running.id !== request.id) running.controller.abort(); return }
    if (!navigator.locks) {
      void changeJournal(workspaceId, request.id, j => ({ ...j, phase: 'error', message: 'Open LuminRAG over HTTPS in a browser that supports Web Locks to resume this upload.' }))
      return
    }
    const controller = new AbortController()
    running = { id: request.id, controller }
    void navigator.locks.request(`lumin-transfer:${workspaceId}`, { signal: controller.signal }, async () => {
      const row = await readJournal(workspaceId)
      if (row?.id !== request.id || !canTransfer(row)) return
      const job = await sendTransfer(row, controller.signal, (index, offset, bytes) => {
        if (current?.id === request.id && current.offsets[index] === offset) publish(bytes)
      })
      if (job && mounted && workspaceId === activeWorkspaceId()) callbacks.onJobStarted(job, workspaceId)
    }).catch(async error => {
      if (!controller.signal.aborted && mounted) await changeJournal(workspaceId, request.id, j => canTransfer(j) ? { ...j, phase: 'error', message: errorMessage(error) } : undefined)
    }).finally(() => {
      running = undefined
      // A quick pause/resume can arrive before the cancelled request settles.
      if (mounted && controller.signal.aborted) reconcile()
    })
  }
  const subscription = liveQuery(() => readJournal(workspaceId)).subscribe(row => {
    if (!mounted) return
    current = row
    reconcile()
  }, error => window.dispatchEvent(new CustomEvent('lumin-storage-error', { detail: errorMessage(error) })))
  window.addEventListener('online', reconcile)
  window.addEventListener('offline', reconcile)
  return () => {
    mounted = false
    running?.controller.abort()
    subscription.unsubscribe()
    window.removeEventListener('online', reconcile)
    window.removeEventListener('offline', reconcile)
  }
}
