import { useEffect, useState } from 'react'
import type { GraphData } from '../../types'
import { apiJson, errorMessage } from '../../utils/api'

export type ExplorerView =
  | { view: 'topics' }
  | { view: 'topic' | 'concept'; node_id: string }
  | { view: 'search'; query: string }
  | { view: 'answer'; hops: readonly string[] }

export interface ExplorerPage extends GraphData {
  total: number
  offset: number
  has_more: boolean
  child_counts: Record<string, number>
  edge_total: number
}

export const PAGE_SIZE = 12

export function fetchExplorerPage(workspaceId: string, view: ExplorerView, offset: number, signal: AbortSignal) {
  return apiJson<ExplorerPage>('/api/graph/explore', {
    method: 'POST', json: { ...view, offset, limit: PAGE_SIZE },
    workspaceId, signal, cache: 'no-store',
  })
}

type Result = { page: ExplorerPage; error?: never } | { page?: never; error: string }

export function useExplorerPage(workspaceId: string, revision: number, view: ExplorerView, offset: number) {
  const [attempt, setAttempt] = useState(0)
  const [result, setResult] = useState<{ key: string; value: Result }>()
  const key = JSON.stringify([workspaceId, revision, view, offset, attempt])

  useEffect(() => {
    const controller = new AbortController()
    const publish = (value: Result) => {
      if (!controller.signal.aborted) setResult({ key, value })
    }
    fetchExplorerPage(workspaceId, view, offset, controller.signal)
      .then(page => publish({ page }), cause => publish({ error: errorMessage(cause) }))
    return () => controller.abort()
  }, [workspaceId, view, offset, key])

  const current = result?.key === key ? result.value : undefined
  return { page: current?.page, error: current?.error, retry: () => setAttempt(value => value + 1) }
}
