import { useEffect, useRef, useState, type FormEvent } from 'react'
import { ApiError, assertSecureCredentialTransport, errorMessage, isAbortError } from '../utils/api'
import { createSession, fetchAuthStatus } from '../utils/auth'
import Modal from './Modal'
import BrandMark from './BrandMark'

interface Props {
  /** Set when the auth status check itself failed (network / server error). */
  statusError: string | null
  onRetryStatus: () => void
  onAuthenticated: () => void
}

/**
 * Full-screen access-key prompt shown in token mode before any protected data
 * loads. The key lives only in this component's state and is exchanged for an
 * HttpOnly session cookie; it is cleared as soon as the exchange succeeds.
 */
export default function AccessGate({ statusError, onRetryStatus, onAuthenticated }: Props) {
  const [accessKey, setAccessKey] = useState('')
  const [submitting, setSubmitting] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const lifetimeRef = useRef<AbortController | null>(null)
  let transportError: string | null = null
  try { assertSecureCredentialTransport('/api/auth/session') } catch (cause) { transportError = errorMessage(cause) }

  useEffect(() => {
    const controller = new AbortController()
    lifetimeRef.current = controller
    return () => controller.abort()
  }, [])

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault()
    const key = accessKey.trim()
    if (!key || submitting || transportError) return
    const signal = lifetimeRef.current?.signal
    setSubmitting(true)
    setError(null)
    try {
      await createSession(key, signal)
      setAccessKey('')
      // Confirm the browser actually kept the cookie before unlocking
      const status = await fetchAuthStatus(signal)
      if (!status.authenticated) {
        setError('The server accepted the key, but the session cookie was not stored. Make sure the app and API are served from the same site.')
        return
      }
      onAuthenticated()
    } catch (err) {
      if (signal?.aborted || isAbortError(err)) return
      if (err instanceof ApiError && (err.status === 401 || err.status === 403)) {
        setError('Invalid access key.')
      } else if (err instanceof ApiError && err.status === 429) {
        setError('Too many attempts. Wait a moment and try again.')
      } else {
        setError(`Could not connect: ${errorMessage(err)}`)
      }
    } finally {
      if (!signal?.aborted) setSubmitting(false)
    }
  }

  return <Modal labelledBy="access-title" className="settings-dialog access-dialog">
    <header className="access-heading"><BrandMark /><h2 id="access-title">Connect to LuminRAG</h2></header>
    {statusError ? <>
      <p role="alert">{statusError}</p>
      <button className="primary-action" onClick={onRetryStatus}>Retry</button>
    </> : <form onSubmit={handleSubmit}>
      <label>Server access key
        <input type="password" name="access-key" autoComplete="off" autoFocus
          value={accessKey} onChange={event => setAccessKey(event.target.value)}
          aria-label="Access key" disabled={submitting || !!transportError} />
      </label>
      {transportError && <p role="alert">{transportError}</p>}
      {error && <p role="alert">{error}</p>}
      <button className="primary-action" disabled={!accessKey.trim() || submitting || !!transportError}>
        {submitting ? 'Connecting…' : 'Connect'}
      </button>
    </form>}
  </Modal>
}
