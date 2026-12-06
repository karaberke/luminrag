import { useEffect, useRef, useState } from 'react'
import { errorMessage } from '../../utils/api'
import { fetchExplorerPage } from './useExplorerPage'
import { TopicExpansion, topicChildPage, type TopicBranch, type TopicChildPage, type TopicNode } from './topicExpansion'

const MAX_CACHED_PAGES = 32
const pageKey = (id: string, offset: number) => `${offset}/${id}`

export function useTopicBranches(workspaceId: string) {
  const [expansion, setExpansion] = useState(() => new TopicExpansion())
  const requests = useRef(new Map<TopicBranch, AbortController>())
  // TopicOverview remounts on a graph revision or workspace switch.
  const recent = useRef(new Map<string, TopicChildPage>())

  useEffect(() => {
    const pending = new Set([...expansion.open.values()].filter(branch => !branch.error && branch.page?.offset !== branch.offset))
    for (const [branch, request] of requests.current) {
      if (!pending.has(branch)) {
        request.abort()
        requests.current.delete(branch)
      }
    }
    for (const branch of pending) {
      if (requests.current.has(branch)) continue
      const request = new AbortController()
      requests.current.set(branch, request)
      const settle = (result: Pick<TopicBranch, 'page' | 'error'>) => {
        if (request.signal.aborted) return
        setExpansion(current => current.replace(branch, result))
      }
      fetchExplorerPage(workspaceId, { view: 'topic', node_id: branch.node.id }, branch.offset, request.signal)
        .then(response => {
          if (request.signal.aborted) return
          const page = topicChildPage(response)
          const cache = recent.current
          cache.set(pageKey(branch.node.id, branch.offset), page)
          const oldest = cache.keys().next()
          if (cache.size > MAX_CACHED_PAGES && !oldest.done) cache.delete(oldest.value)
          settle({ page })
        }, cause => settle({ error: errorMessage(cause) || 'Could not load child concepts.' }))
    }
  }, [workspaceId, expansion])

  useEffect(() => {
    const active = requests.current
    return () => {
      for (const request of active.values()) request.abort()
      active.clear()
    }
  }, [])

  function toggle(node: TopicNode) {
    const page = recent.current.get(pageKey(node.id, 0))
    setExpansion(current => current.toggle(node, page))
  }
  function showPage(id: string, offset: number) {
    const page = recent.current.get(pageKey(id, offset))
    setExpansion(current => {
      const branch = current.open.get(id)
      return branch ? current.replace(branch, { page: page ?? branch.page, offset, error: undefined }) : current
    })
  }

  return { expansion, toggle, showPage }
}
