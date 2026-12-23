import { useEffect, useState } from 'react'
import type { GraphData } from '../../types'
import { apiJson, errorMessage } from '../../utils/api'
import type { TopicMapData } from './TopicOverview'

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

export interface ExplorerSource {
  id: string
  topics: (signal: AbortSignal) => Promise<TopicMapData>
  page: (view: ExplorerView, offset: number, signal: AbortSignal) => Promise<ExplorerPage>
}

export function workspaceExplorer(workspaceId: string): ExplorerSource {
  return {
    id: workspaceId,
    topics: signal => apiJson<TopicMapData>('/api/graph/topics/map', { workspaceId, signal, cache: 'no-store' }),
    page: (view, offset, signal) => apiJson<ExplorerPage>('/api/graph/explore', {
      method: 'POST', json: { ...view, offset, limit: PAGE_SIZE },
      workspaceId, signal, cache: 'no-store',
    }),
  }
}

type Result = { page: ExplorerPage; error?: never } | { page?: never; error: string }

export function useExplorerPage(source: ExplorerSource, revision: number, view: ExplorerView, offset: number) {
  const [attempt, setAttempt] = useState(0)
  const [result, setResult] = useState<{ key: string; value: Result }>()
  const key = JSON.stringify([source.id, revision, view, offset, attempt])

  useEffect(() => {
    const controller = new AbortController()
    const publish = (value: Result) => {
      if (!controller.signal.aborted) setResult({ key, value })
    }
    source.page(view, offset, controller.signal)
      .then(page => publish({ page }), cause => publish({ error: errorMessage(cause) }))
    return () => controller.abort()
  }, [source, view, offset, key])

  const current = result?.key === key ? result.value : undefined
  return { page: current?.page, error: current?.error, retry: () => setAttempt(value => value + 1) }
}
