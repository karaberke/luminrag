import { useEffect, useState } from 'react'
import Modal from './Modal'
import { errorMessage } from '../utils/api'
import { cancelUpload, observeUploads, pauseUpload, resumeUpload, type UploadProgress } from '../utils/uploadQueue'
import { formatBytes } from '../utils/formatBytes'

const phaseLabel: Record<UploadProgress['phase'], string> = {
  uploading: 'Uploading', offline: 'Waiting for connection', paused: 'Upload paused',
  retrying: 'Retrying upload', finalizing: 'Starting processing', error: 'Upload needs attention',
}

interface Props {
  workspaceId: string
  onJobStarted: (jobId: string, workspaceId: string) => void
  onSettings: () => void
}

export default function UploadActivity({ workspaceId, onJobStarted, onSettings }: Props) {
  const [upload, setUpload] = useState<UploadProgress | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const [confirmId, setConfirmId] = useState<string | null>(null)
  useEffect(() => observeUploads(workspaceId, { onChange: setUpload, onJobStarted }), [workspaceId, onJobStarted])

  async function act(action: (workspace: string, transfer: string) => Promise<void>) {
    if (!upload) return
    setBusy(true)
    setError(null)
    try { await action(workspaceId, upload.id) }
    catch (reason) { setError(errorMessage(reason)) }
    finally { setBusy(false) }
  }

  if (!upload) return error && <div className="workspace-notice" role="alert">{error}</div>
  // The browser can finish writing the last part before the server acknowledges it.
  const progress = upload.confirmed >= upload.total ? upload.total
    : Math.min(upload.total - 1, upload.confirmed + (upload.inFlight ?? 0))
  const percent = Math.floor(100 * progress / Math.max(upload.total, 1))
  const bytes = `${formatBytes(upload.confirmed)} of ${formatBytes(upload.total)} confirmed`
  const canResume = upload.phase === 'paused' || upload.phase === 'error'
  return <section className="upload-activity" aria-label="Material upload">
    <div className="upload-activity-row">
      <div className="upload-activity-title">
        <strong role="status">{phaseLabel[upload.phase]}</strong>
        <span title={upload.name}>{upload.name}</span>
      </div>
      <div className="upload-activity-progress">
        <progress max={Math.max(upload.total, 1)} value={progress} aria-label="Upload progress" aria-valuetext={`${percent}%, ${bytes}`} />
        <span>{percent}% · {bytes}</span>
      </div>
      <div className="upload-controls">
        {upload.needsProvider && <button onClick={onSettings}>Connect AI</button>}
        {upload.canPause && <button disabled={busy} onClick={() => void act(pauseUpload)}>Pause</button>}
        {canResume && <button disabled={busy} onClick={() => void act(resumeUpload)}>Resume</button>}
        {upload.canCancel && <button disabled={busy} onClick={() => {
          if (upload.needsConfirmation) setConfirmId(upload.id)
          else void act(cancelUpload)
        }}>{upload.needsConfirmation ? 'Forget upload' : 'Cancel'}</button>}
      </div>
    </div>
    {upload.message && <p className="upload-detail" role="status">{upload.message}</p>}
    {error && <p className="upload-detail" role="alert">{error}</p>}
    {confirmId === upload.id && upload.needsConfirmation && <Modal labelledBy="forget-upload-title" onClose={() => setConfirmId(null)} alert>
      <h2 id="forget-upload-title">Forget this upload?</h2>
      <p>The server may have started processing these files. Forgetting the upload removes its local recovery record. Processing may continue on the server.</p>
      <div className="dialog-actions"><button autoFocus onClick={() => setConfirmId(null)}>Keep upload</button>
        <button className="danger-action" onClick={() => { setConfirmId(null); void act((workspace, transfer) => cancelUpload(workspace, transfer, true)) }}>Forget upload</button></div>
    </Modal>}
  </section>
}
