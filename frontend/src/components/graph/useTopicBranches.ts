import { useEffect, useMemo, useRef, useState } from 'react'
import type { GraphNode } from '../../types'
import { errorMessage } from '../../utils/api'
import { fetchExplorerPage, type ExplorerPage } from './useExplorerPage'

export type OutlineNode = Pick<GraphNode, 'id' | 'name' | 'node_type'>

export interface TopicBranch {
  node: OutlineNode
  offset: number
  page?: ExplorerPage
  error?: string
}

type Branches = Map<string, TopicBranch>
const MAX_CACHED_PAGES = 32
const pageKey = (id: string, offset: number) => `${offset}/${id}`

/** Shared children stay open while any expanded parent still displays them. */
function reachable(open: Branches): Branches {
  const ordered: Branches = new Map()
  const visit = (branch: TopicBranch) => ordered.set(branch.node.id, branch)
  for (const branch of open.values()) if (branch.node.node_type === 'topic') visit(branch)
  // Map iteration visits newly added descendants in parent-first order, even with cycles.
  for (const branch of ordered.values()) {
    for (const child of branch.page?.nodes.slice(1) ?? []) {
      const nested = open.get(child.id)
      if (nested && !ordered.has(child.id)) visit(nested)
    }
  }
  return ordered
}

export function useTopicBranches(workspaceId: string) {
  const [branches, setBranches] = useState<Branches>(() => new Map())
  const requests = useRef(new Map<TopicBranch, AbortController>())
  // TopicOverview remounts on a graph revision or workspace switch.
  const recent = useRef(new Map<string, ExplorerPage>())

  useEffect(() => {
    const pending = new Set([...branches.values()].filter(branch => !branch.error && branch.page?.offset !== branch.offset))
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
      const settle = (result: TopicBranch) => {
        if (request.signal.aborted) return
        setBranches(current => {
          if (current.get(branch.node.id) !== branch) return current
          return reachable(new Map(current).set(branch.node.id, result))
        })
      }
      fetchExplorerPage(workspaceId, { view: 'topic', node_id: branch.node.id }, branch.offset, request.signal)
        .then(page => {
          if (request.signal.aborted) return
          const cache = recent.current
          cache.set(pageKey(branch.node.id, branch.offset), page)
          const oldest = cache.keys().next()
          if (cache.size > MAX_CACHED_PAGES && !oldest.done) cache.delete(oldest.value)
          settle({ ...branch, page })
        }, cause => settle({ ...branch, error: errorMessage(cause) || 'Could not load child concepts.' }))
    }
  }, [workspaceId, branches])

  useEffect(() => {
    const active = requests.current
    return () => {
      for (const request of active.values()) request.abort()
      active.clear()
    }
  }, [])

  function toggle(node: OutlineNode) {
    const page = recent.current.get(pageKey(node.id, 0))
    setBranches(current => {
      const next = new Map(current)
      if (next.has(node.id)) next.delete(node.id)
      else next.set(node.id, { node, offset: 0, page })
      return reachable(next)
    })
  }
  function showPage(id: string, offset: number) {
    const page = recent.current.get(pageKey(id, offset))
    setBranches(current => {
      const branch = current.get(id)
      return branch ? reachable(new Map(current).set(id, { node: branch.node, page: page ?? branch.page, offset })) : current
    })
  }

  const pages = useMemo(() => [...branches.values()].flatMap(branch => branch.page ? [branch.page] : []), [branches])
  return { branches, pages, toggle, showPage }
}
