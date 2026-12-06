import { useEffect, useEffectEvent, useRef, useState } from 'react'
import type { Message } from '../types'
import { activeWorkspaceId, db, workspaceGeneration } from '../storage/db'
import { errorMessage } from '../utils/api'
import { restoreSelectedWorkspace } from '../utils/workspaces'

interface WorkspaceView {
  leaving: () => void
  changed: () => void
  restored: (id: string, messages: Message[]) => void
}

type Activation = { phase: 'restoring' } | { phase: 'ready' } | { phase: 'failed'; message: string }

/** Coordinates browser selection, server restoration and the point when protected views may read. */
export function useWorkspaceSession(connected: boolean, hosted: boolean, view: WorkspaceView) {
  const [workspaceId, setWorkspaceId] = useState(activeWorkspaceId)
  const [activation, setActivation] = useState<Activation>({ phase: 'restoring' })
  const [leaving, setLeaving] = useState(false)
  const [attempt, setAttempt] = useState(0)
  const previousWorkspace = useRef<string | null>(null)
  const onLeaving = useEffectEvent(view.leaving)
  const onChanged = useEffectEvent(view.changed)
  const onRestored = useEffectEvent(view.restored)

  useEffect(() => {
    let revision = 0
    let selected = activeWorkspaceId()
    const activate = async () => {
      const request = ++revision
      setActivation({ phase: 'restoring' })
      if (!connected) return
      try {
        const id = await restoreSelectedWorkspace(previousWorkspace.current, hosted)
        if (request !== revision || id !== activeWorkspaceId()) return
        const generation = workspaceGeneration(id)
        const saved = await db.chats.get(id)
        if (request !== revision || id !== activeWorkspaceId() || workspaceGeneration(id) !== generation) return
        selected = id
        previousWorkspace.current = id
        setWorkspaceId(id)
        onRestored(id, (saved?.messages ?? []).map((message) => ({ ...message, timestamp: new Date(message.timestamp) })))
        setActivation({ phase: 'ready' })
      } catch (error) {
        if (request === revision) {
          setWorkspaceId(activeWorkspaceId())
          setActivation({ phase: 'failed', message: errorMessage(error) })
        }
      }
    }
    const startDeparture = () => {
      onLeaving()
      setLeaving(true)
    }
    const endDeparture = () => setLeaving(false)
    const change = () => {
      const next = activeWorkspaceId()
      if (selected && next !== selected) previousWorkspace.current = selected
      selected = next
      setWorkspaceId(next)
      setLeaving(false)
      onChanged()
      void activate()
    }
    window.addEventListener('lumin-workspace-changing', startDeparture)
    window.addEventListener('lumin-workspace-transition-ended', endDeparture)
    window.addEventListener('lumin-workspace-changed', change)
    void activate()
    return () => {
      revision++
      window.removeEventListener('lumin-workspace-changing', startDeparture)
      window.removeEventListener('lumin-workspace-transition-ended', endDeparture)
      window.removeEventListener('lumin-workspace-changed', change)
    }
  }, [connected, hosted, attempt])

  return {
    workspaceId,
    ready: connected && !leaving && activation.phase === 'ready',
    canLeaveFailedSelection: connected && !leaving && activation.phase === 'failed',
    error: activation.phase === 'failed' ? activation.message : null,
    retry: () => setAttempt((value) => value + 1),
  }
}
