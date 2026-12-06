import { useEffect, useMemo, useState } from 'react'
import type { GraphChangedDetail, GraphData, GraphOp } from '../../types'
import { apiJson, errorMessage } from '../../utils/api'
import { normalizeGraphConnections } from '../../utils/connections'
import GraphPanel from '../GraphPanel'
import { applyNodeUpdates, highlightGraphTrace } from '../../utils/graph'
import GraphNodeInspector from './GraphNodeInspector'
import { applyGraphOps } from './useGraphStore'

interface Props {
  workspaceId: string
  revision: number
  answerIds: readonly string[]
  readingSize: number
  active: boolean
  maximized: boolean
  fullscreen: boolean
  onClose: () => void
  onDone: () => void
  onMaximize: () => void
  onFullscreen: () => void
}

export default function WorkspaceGraphEditor({ workspaceId, revision, readingSize, answerIds, active, maximized, fullscreen, onClose, onDone, onMaximize, onFullscreen }: Props) {
  const [graph, setGraph] = useState<GraphData | null>(null)
  const [error, setError] = useState('')
  const [attempt, setAttempt] = useState(0)
  const [selectedId, setSelectedId] = useState<string | null>(null)
  useEffect(() => {
    let controller: AbortController
    const load = async (snapshot?: GraphData) => {
      controller?.abort()
      const request = new AbortController()
      controller = request
      try {
        const data = snapshot ?? await apiJson<GraphData>('/api/graph', { workspaceId, signal: request.signal, cache: 'no-store' })
        const normalized = await normalizeGraphConnections(data)
        if (request.signal.aborted) return
        setGraph(normalized)
        setError('')
      } catch (cause) { if (!request.signal.aborted) setError(errorMessage(cause)) }
    }
    const changed = (event: Event) => {
      const change = (event as CustomEvent<GraphChangedDetail | undefined>).detail
      if (!change?.workspaceId || change.workspaceId === workspaceId) void load(change?.graph)
    }
    void load()
    window.addEventListener('lumin-graph-changed', changed)
    return () => {
      controller.abort()
      window.removeEventListener('lumin-graph-changed', changed)
    }
  }, [workspaceId, attempt])
  const mutate = (op: GraphOp) => { applyGraphOps([op]).catch(cause => setError(errorMessage(cause))) }
  const displayGraph = useMemo(() => graph && answerIds.length ? highlightGraphTrace(graph, answerIds) : graph, [graph, answerIds])
  const updateNode = async (id: string, updates: Record<string, unknown>) => {
    await applyGraphOps([{ op: 'update_node', id, updates }])
    setGraph(current => current && applyNodeUpdates(current, id, updates))
  }
  const selected = graph?.nodes.find(node => node.id === selectedId)
  return <>
    {error && <p role="alert" className="workspace-notice">{error}<button onClick={() => setAttempt(value => value + 1)}>Retry editor</button></p>}
    {displayGraph ? <GraphPanel graph={displayGraph} scope="full" editMode onEditModeChange={onDone} onClose={onClose}
      onNodeClick={node => setSelectedId(id => id === node.id ? null : node.id)} selectedNodeId={selected?.id ?? null}
      active={active} maximized={maximized} fullscreen={fullscreen} readingSize={readingSize}
      onMaximize={onMaximize} onFullscreen={onFullscreen} onViewDetails={setSelectedId}
      onAddNode={payload => mutate({ op: 'add_node', node: { ...payload, id: crypto.randomUUID() } })}
      onConnectNodes={(source, target, relation) => mutate({ op: 'add_edge', edge: { source, target, relation } })}
    /> : <div className="graph-header"><button className="graph-button" onClick={onDone}>‹ Back to browsing</button>
      {!error && <p role="status">Loading graph editor…</p>}</div>}
    {graph && selected && <GraphNodeInspector key={selected.id} node={selected} graph={graph} workspaceId={workspaceId}
      revision={revision} onUpdateNode={updateNode} onClose={() => setSelectedId(null)} />}
  </>
}
