import type { GraphNode } from '../types'

interface AnswerGraphState {
  workspaceId: string
  pendingId: string | null
  selectedId: string | null
  traces: ReadonlyMap<string, readonly string[]>
}

type GraphEvent =
  | { type: 'reset'; workspaceId: string }
  | { type: 'positions'; workspaceId: string; nodes: readonly GraphNode[] }
  | { type: 'question' | 'select'; workspaceId: string; answerId: string }
  | { type: 'answered'; workspaceId: string; answerId: string; hops: readonly string[] }

export function emptyAnswerGraph(workspaceId: string): AnswerGraphState {
  return { workspaceId, pendingId: null, selectedId: null, traces: new Map() }
}

/** A question can finish after a semantic edit or after its workspace was closed. */
export function reduceAnswerGraph(state: AnswerGraphState, event: GraphEvent): AnswerGraphState {
  if (event.type === 'reset') return emptyAnswerGraph(event.workspaceId)
  if (event.workspaceId !== state.workspaceId) return state
  switch (event.type) {
    case 'positions': {
      if (!state.traces.size) return state
      const ids = new Set(event.nodes.map(node => node.id))
      for (const hops of state.traces.values()) {
        if (hops.some(id => !ids.has(id))) return emptyAnswerGraph(state.workspaceId)
      }
      return state
    }
    case 'question':
      return { ...state, pendingId: event.answerId, selectedId: event.answerId }
    case 'select':
      return state.traces.has(event.answerId) ? { ...state, selectedId: event.answerId } : state
    case 'answered': {
      if (event.answerId !== state.pendingId) return state
      const traces = new Map(state.traces)
      if (event.hops.length) traces.set(event.answerId, event.hops)
      return { ...state, pendingId: null, traces }
    }
  }
}
