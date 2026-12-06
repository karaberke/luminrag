import type { GraphChangedDetail, GraphData } from '../types'
import { ASSOCIATION_VERSION } from './connections'
import { applyNodeUpdates, graphTopologyKey, highlightGraphTrace } from './graph'

const emptyGraph: GraphData = { nodes: [], edges: [], association_version: ASSOCIATION_VERSION }

interface AnswerGraphState {
  workspaceId: string
  base: GraphData | null
  awaitingSemanticRefresh: boolean
  pendingId: string | null
  selectedId: string | null
  traces: ReadonlyMap<string, readonly string[]>
}

type GraphEvent =
  | { type: 'reset'; workspaceId: string }
  | { type: 'refresh'; workspaceId: string; edit?: Partial<GraphChangedDetail> | null }
  | { type: 'loaded'; workspaceId: string; graph: GraphData }
  | { type: 'question' | 'select'; workspaceId: string; answerId: string }
  | { type: 'answered'; workspaceId: string; answerId: string; hops: readonly string[] }
  | { type: 'clearChat' }
  | { type: 'patchNode'; workspaceId: string; nodeId: string; updates: Record<string, unknown> }

const noTraces = { pendingId: null, selectedId: null, traces: new Map<string, readonly string[]>() }

export function emptyAnswerGraph(workspaceId: string): AnswerGraphState {
  return { workspaceId, base: null, awaitingSemanticRefresh: false, ...noTraces }
}

export function reduceAnswerGraph(state: AnswerGraphState, event: GraphEvent): AnswerGraphState {
  switch (event.type) {
    case 'reset':
      return emptyAnswerGraph(event.workspaceId)
    case 'clearChat':
      return { ...state, ...noTraces }
    case 'refresh':
      if (event.workspaceId !== state.workspaceId) return emptyAnswerGraph(event.workspaceId)
      if (event.edit?.positionOnly === true && event.edit.workspaceId === state.workspaceId) return state
      // A failed or superseded semantic refresh still invalidates earlier query results.
      return { ...state, ...noTraces, awaitingSemanticRefresh: true }
  }
  if (event.workspaceId !== state.workspaceId) return state
  switch (event.type) {
    case 'question':
      return { ...state, pendingId: event.answerId, selectedId: event.answerId }
    case 'answered': {
      if (event.answerId !== state.pendingId) return state
      const traces = new Map(state.traces)
      if (event.hops.length) traces.set(event.answerId, event.hops)
      return { ...state, pendingId: null, traces }
    }
    case 'select':
      return state.traces.has(event.answerId) ? { ...state, selectedId: event.answerId } : state
    case 'loaded': {
      const { nodes, edges, association_version } = event.graph
      const base = {
        nodes: nodes.map(node => ({ ...node, highlighted: false, hopIndex: undefined })),
        edges: edges.map(edge => ({ ...edge, highlighted: false })),
        association_version,
      }
      // Queries submitted after a semantic edit already belong to the new graph.
      const changed = state.base && !state.awaitingSemanticRefresh && (
        state.base.association_version !== association_version || graphTopologyKey(state.base) !== graphTopologyKey(base)
      )
      return { ...state, base, awaitingSemanticRefresh: false, ...(changed ? noTraces : {}) }
    }
    case 'patchNode':
      return state.base ? { ...state, base: applyNodeUpdates(state.base, event.nodeId, event.updates) } : state
  }
}

export function visibleAnswerGraph(state: AnswerGraphState): GraphData {
  const base = state.base ?? emptyGraph
  const id = state.selectedId
  const hops = id && state.traces.get(id)
  return id && hops ? highlightGraphTrace(base, hops, id) : base
}
