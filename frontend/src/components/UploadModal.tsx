import { useEffect, useRef, useState } from 'react'
import Modal from './Modal'
import { bindOriginalsToJob, discardStagedOriginals, stageOriginals, withOriginalsLock } from '../storage/db'
import { apiJson, errorMessage } from '../utils/api'
import { formatBytes } from '../utils/formatBytes'
import { startUpload } from '../utils/uploadQueue'

export interface UploadCapabilities {
  resumable_uploads?: boolean
  upload_chunk_bytes?: number
  max_file_bytes?: number
  max_batch_files?: number
  max_batch_bytes?: number
  accepted_extensions?: string[]
}

interface Props {
  workspaceId: string
  features: UploadCapabilities
  onClose: () => void
  onJobStarted: (jobId: string, workspaceId: string) => void
}

interface FileEntry {
  file: File
  slides: boolean
}

const defaultExtensions = '.pdf,.jpg,.jpeg,.png,.webp,.docx,.pptx,.xlsx,.html,.htm,.epub,.md,.markdown,.txt'.split(',')

async function uploadMultipart(entries: FileEntry[], workspaceId: string, signal: AbortSignal): Promise<string> {
  return withOriginalsLock(workspaceId, async () => {
    signal.throwIfAborted()
    const staged = await stageOriginals(entries.map(({ file }) => file), workspaceId)
    try {
      const form = new FormData()
      for (const { file } of entries) form.append('files', file, file.name)
      form.append('slides', JSON.stringify(entries.filter(entry => entry.slides).map(entry => entry.file.name)))
      const { job_id } = await apiJson<{ job_id: string }>('/api/ingest', { method: 'POST', body: form, signal, workspaceId })
      await bindOriginalsToJob(staged, job_id)
      return job_id
    } catch (error) {
      await discardStagedOriginals(staged)
      throw error
    }
  }, true)
}

export default function UploadModal({ workspaceId, features, onClose, onJobStarted }: Props) {
  const [entries, setEntries] = useState<FileEntry[]>([])
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [dragging, setDragging] = useState(false)
  const input = useRef<HTMLInputElement>(null)
  const submission = useRef<AbortController | null>(null)
  const accepted = features.accepted_extensions?.length ? features.accepted_extensions : defaultExtensions
  const maxFile = features.max_file_bytes ?? 50 * 1024 ** 2
  const maxBatch = features.max_batch_bytes

  useEffect(() => () => submission.current?.abort(), [])

  function addFiles(list: FileList | null) {
    if (!list || busy) return
    const incoming = Array.from(list)
    setError(null)
    setEntries(current => {
      const selected = new Map(current.map(entry => [entry.file.name, entry]))
      for (const file of incoming) {
        if (!selected.has(file.name)) selected.set(file.name, { file, slides: false })
      }
      return Array.from(selected.values())
    })
  }

  async function submit() {
    if (!entries.length || submission.current) return
    const controller = new AbortController()
    submission.current = controller
    setBusy(true)
    setError(null)
    try {
      if (features.max_batch_files && entries.length > features.max_batch_files) {
        throw new Error(`Choose up to ${features.max_batch_files} files per batch.`)
      }
      let total = 0
      for (const { file } of entries) {
        if (!accepted.some(ext => file.name.toLowerCase().endsWith(ext))) throw new Error(`Unsupported file type for ${file.name}.`)
        if (file.size === 0) throw new Error(`${file.name} is empty.`)
        if (file.size > maxFile) throw new Error(`${file.name} exceeds the ${formatBytes(maxFile)} file limit.`)
        total += file.size
      }
      if (maxBatch && total > maxBatch) throw new Error(`These files exceed the ${formatBytes(maxBatch)} batch limit. Remove a file and upload it separately.`)
      if (features.resumable_uploads) {
        await startUpload(workspaceId, entries, features.upload_chunk_bytes)
      } else {
        const job = await uploadMultipart(entries, workspaceId, controller.signal)
        onJobStarted(job, workspaceId)
      }
      if (!controller.signal.aborted) onClose()
    } catch (reason) {
      if (!controller.signal.aborted) setError(errorMessage(reason))
    } finally {
      if (!controller.signal.aborted) setBusy(false)
      submission.current = null
    }
  }

  return <Modal labelledBy="upload-title" onClose={busy ? undefined : onClose} className="upload-dialog">
    <div className="dialog-header"><h2 id="upload-title">Add materials</h2></div>
    <div onDragOver={event => { event.preventDefault(); if (!busy) setDragging(true) }}
      onDragLeave={() => setDragging(false)}
      onDrop={event => { event.preventDefault(); setDragging(false); addFiles(event.dataTransfer.files) }}>
      <input ref={input} type="file" accept={accepted.join(',')} multiple hidden disabled={busy}
        onChange={event => { addFiles(event.target.files); event.target.value = '' }} />
      <button className="lumin-dropzone" data-dragging={dragging} aria-label="Choose files" disabled={busy}
        onClick={() => input.current?.click()}>
        Drop files here or choose files
        <small>{formatBytes(maxFile)} per file{maxBatch && ` · ${formatBytes(maxBatch)} per batch`}</small>
      </button>
    </div>
    <details className="upload-formats"><summary>Supported file types</summary>{accepted.join(', ')}</details>
    {entries.length > 0 && <ul className="upload-files" aria-label="Selected files">
      {entries.map(({ file, slides }) => <li key={file.name}>
        <span title={file.name}>{file.name}</span>
        {file.name.toLowerCase().endsWith('.pdf') && <label><input type="checkbox" checked={slides} disabled={busy}
          aria-label={`Treat ${file.name} as slides`}
          onChange={() => setEntries(current => current.map(entry => entry.file === file ? { ...entry, slides: !entry.slides } : entry))} /> Slides</label>}
        <button disabled={busy} aria-label={`Remove ${file.name}`}
          onClick={() => { setEntries(current => current.filter(entry => entry.file !== file)); setError(null) }}>Remove</button>
      </li>)}
    </ul>}
    {error && <p role="alert">{error}</p>}
    {features.resumable_uploads && <p className="upload-hint">You can keep working during upload. Reopen this workspace to resume after closing the tab.</p>}
    <div className="dialog-actions">
      <button disabled={busy} onClick={onClose}>Cancel</button>
      <button className="primary-action" disabled={busy || !entries.length} onClick={() => void submit()}>
        {busy ? (features.resumable_uploads ? 'Saving files…' : 'Uploading…') : 'Upload & Ingest'}
      </button>
    </div>
  </Modal>
}
