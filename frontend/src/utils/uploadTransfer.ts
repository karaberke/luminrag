import { activeWorkspaceId, readStagedOriginals, workspaceGeneration, type RawFileRecord } from '../storage/db'
import { canTransfer, changeJournal, finishTransfer, type UploadJournal } from '../storage/uploadJournal'
import { apiFetch, apiUploadPart, ApiError, errorMessage, readErrorDetail } from './api'
import { getLlmConnectionId, getLlmSettings, PROVIDER_DETAILS } from './settings'

export const UPLOADS_PATH = '/api/ingest/uploads'
export const DEFAULT_PART = 4 * 1024 * 1024
const MIN_PART = 64 * 1024

class TransferError extends ApiError {
  retryAfter: number
  constructor(status: number, detail: string, retryAfter = 0) {
    super(status, detail)
    this.retryAfter = retryAfter
  }
}

async function checked(response: Response) {
  if (response.ok) return response
  const after = response.headers.get('Retry-After')
  const seconds = after && !/^\d+$/.test(after) ? (Date.parse(after) - Date.now()) / 1000 : Number(after)
  const detail = await readErrorDetail(response)
  // A reverse proxy may return an entire branded HTML page.
  throw new TransferError(response.status, /^\s*</.test(detail) ? response.statusText : detail.slice(0, 400),
    Number.isFinite(seconds) ? Math.max(0, seconds * 1000) : 0)
}

function waitForRetry(ms: number, signal: AbortSignal) {
  return new Promise<void>((resolve, reject) => {
    signal.throwIfAborted()
    function aborted() { clearTimeout(timer); reject(signal.reason) }
    const timer = setTimeout(() => { signal.removeEventListener('abort', aborted); resolve() }, ms)
    signal.addEventListener('abort', aborted, { once: true })
  })
}

class ConnectionChanged extends Error {}

function requireProvider(j: UploadJournal) {
  const current = getLlmSettings()
  const expected = j.provider
  const name = PROVIDER_DETAILS[expected.provider].name
  if (current.provider !== expected.provider || current.fastModel !== expected.fastModel ||
      current.smartModel !== expected.smartModel || expected.usedKey !== !!current.key) {
    throw new ConnectionChanged(`Restore your ${name} connection and original processing and default answer models in AI settings, then choose Resume.`)
  }
  if (expected.usedKey && (!expected.connectionId || expected.connectionId !== getLlmConnectionId())) {
    throw new ConnectionChanged(`Your ${name} connection changed. Choose Resume to process these files with this tab’s account, or reconnect the original account first.`)
  }
}

type TransferOptions = { workspaceId: string; signal: AbortSignal }

function assertGeneration(expected: string | undefined, actual: string) {
  if (expected && actual !== expected) throw new Error('The knowledge base changed. Discard the old transfer and select your files again.')
}

async function checkpoint(row: UploadJournal, options: TransferOptions, pinGeneration: (generation: string) => Promise<void>) {
  let expected = row.serverGeneration
  let response = await apiFetch(`${UPLOADS_PATH}/${row.id}`, { ...options, cache: 'no-store' })
  if (response.status === 404 || response.status === 410) {
    if (row.committing) throw new Error('The server no longer has the upload receipt. Check your materials before discarding this transfer or starting another ingestion.')
    const generation = response.headers.get('Upload-Generation')
    if (!generation) throw new Error('The server did not identify this workspace. Resume when the upload service is available.')
    assertGeneration(expected, generation)
    // Even if the very first create reply is lost, a restarted workspace cannot receive a stale upload.
    if (!expected) await pinGeneration(generation)
    expected = generation
    response = await apiFetch(UPLOADS_PATH, { ...options, method: 'POST', json: { id: row.id, files: row.files, generation } })
  }
  const status = await (await checked(response)).json()
  if (!status || status.id !== row.id || typeof status.generation !== 'string' || !status.generation ||
      status.job_id != null && (typeof status.job_id !== 'string' || !status.job_id) ||
      !Array.isArray(status.offsets) || status.offsets.length !== row.files.length ||
      status.offsets.some((n: number, i: number) => !Number.isSafeInteger(n) || n < 0 || n > row.files[i].size)) {
    throw new Error('The server returned an invalid upload checkpoint.')
  }
  assertGeneration(expected, status.generation)
  return status as { offsets: number[]; generation: string; job_id: string | null }
}

type ReportPart = (file: number, offset: number, bytes: number) => void

export async function sendTransfer(initial: UploadJournal, signal: AbortSignal, report: ReportPart) {
  const { workspaceId, id } = initial
  const url = `${UPLOADS_PATH}/${id}`
  const visit = workspaceGeneration(workspaceId)
  const options = { workspaceId, signal }
  let files: RawFileRecord[] | undefined
  let row = initial
  let failures = 0
  function assertActive() {
    signal.throwIfAborted()
    if (activeWorkspaceId() !== workspaceId || workspaceGeneration(workspaceId) !== visit) throw new DOMException('Workspace changed', 'AbortError')
  }
  async function save(change: Partial<UploadJournal>) {
    assertActive()
    const updated = await changeJournal(workspaceId, id, j => canTransfer(j) ? { ...j, ...change } : undefined)
    if (!updated) throw new DOMException('Transfer stopped', 'AbortError')
    row = updated
  }

  async function uploadFile(i: number, blob: Blob) {
    while (row.offsets[i] < blob.size) {
      assertActive()
      const offset = row.offsets[i]
      const body = blob.slice(offset, offset + row.chunkBytes)
      const part = `${url}/files/${i}`
      const sent = await apiUploadPart(part, { ...options, method: 'PATCH', body, headers: {
        'Content-Type': 'application/offset+octet-stream', 'Tus-Resumable': '1.0.0', 'Upload-Offset': String(offset),
      } }, bytes => report(i, offset, bytes))
      if (sent.status === 413) {
        if (body.size <= MIN_PART) throw new Error('The proxy rejected the smallest upload part (HTTP 413). Allow requests of at least 64 KiB, then resume.')
        await save({ chunkBytes: Math.max(MIN_PART, Math.floor(body.size / 2)) })
      } else if (sent.status !== 409) {
        await checked(sent)
        const ack = sent.headers.get('Upload-Offset')
        if (sent.status !== 204 || ack !== String(offset + body.size)) throw new Error('The server did not confirm the uploaded bytes.')
        const offsets = [...row.offsets]
        offsets[i] = Number(ack)
        await save({ offsets, message: undefined })
        failures = 0
        continue
      }
      // The part may already be present if an acknowledgement went missing.
      const head = await checked(await apiFetch(part, { ...options, method: 'HEAD', cache: 'no-store', headers: { 'Tus-Resumable': '1.0.0' } }))
      const confirmed = head.headers.get('Upload-Offset')
      const next = Number(confirmed)
      if (!confirmed || !/^\d+$/.test(confirmed) || !Number.isSafeInteger(next) || next > blob.size) throw new Error('The server returned an invalid file offset.')
      if (sent.status === 409 && next === offset) throw new Error('The server rejected this upload offset. Resume to check the session again.')
      const offsets = [...row.offsets]
      offsets[i] = next
      await save({ offsets })
    }
  }

  while (!signal.aborted) {
    assertActive()
    const previouslySubmitted = row.committing
    try {
      const status = await checkpoint(row, options, generation => save({ serverGeneration: generation }))
      if (status.job_id) {
        return await finishTransfer(row, status.job_id)
      }
      const restaging = row.offsets.some((n, i) => status.offsets[i] < n)
      await save({ offsets: status.offsets, serverGeneration: status.generation, phase: 'uploading',
        message: restaging ? 'The server lost part of this upload. Resending from its last confirmed byte.' : undefined })

      if (row.files.some((file, i) => row.offsets[i] < file.size)) {
        files ??= await readStagedOriginals(row.originalsId)
        for (const [i, file] of files.entries()) await uploadFile(i, file.blob)
      }
      // Write intent before submitting. After a lost receipt, a missing session
      // can never silently create another paid ingestion job.
      await save({ phase: 'finalizing', committing: true, message: undefined })
      const assertLlmConnection = () => requireProvider(row)
      assertLlmConnection()
      const response = await apiFetch(`${url}/complete`, { ...options, method: 'POST', assertLlmConnection })
      const result = await (await checked(response)).json()
      if (typeof result?.job_id !== 'string' || !result.job_id) throw new Error('The server did not return an ingestion job identifier.')
      return await finishTransfer(row, result.job_id)
    } catch (error) {
      if (signal.aborted || (error instanceof DOMException && error.name === 'AbortError')) return
      if (error instanceof ConnectionChanged) {
        await save({ phase: 'paused', committing: previouslySubmitted, needsProvider: true, message: error.message })
        return
      }
      const transient = error instanceof TypeError || error instanceof TransferError &&
        (error.status === 408 || error.status === 429 || error.status >= 500)
      if (transient && ++failures <= 5) {
        const delay = Math.max(1000 * 2 ** (failures - 1), error instanceof TransferError ? error.retryAfter : 0)
        await save({ phase: 'retrying', message: 'Connection interrupted or server busy. Retrying…' })
        await waitForRetry(delay, signal)
        continue
      }
      const message = error instanceof SyntaxError
        ? 'The server returned an unreadable upload response. Choose Resume to check the upload status.'
        : errorMessage(error)
      await save({ phase: 'error', message, needsProvider: error instanceof ApiError && [401, 403].includes(error.status) })
      return
    }
  }
}
