import { useEffect, useRef, useState } from 'react'
import type { EvidenceChunk, GraphData, GraphNode } from '../../types'
import { evidenceForNode, type NodeEvidenceState } from '../../utils/graph'
import { apiJson, errorMessage } from '../../utils/api'
import { applyGraphOps } from './useGraphStore'
import NodeDetailPanel from '../NodeDetailPanel'

interface Props {
  node: GraphNode
  graph: GraphData
  workspaceId: string
  revision: number
  onUpdateNode?: (id: string, updates: Record<string, unknown>) => Promise<void>
  onClose: () => void
}

type NodeDetail = GraphNode & { evidence: EvidenceChunk[]; evidence_total: number }
const pageSize = 12

export default function GraphNodeInspector({ node, graph, workspaceId, revision, onUpdateNode, onClose }: Props) {
  const [page, setPage] = useState({ revision, offset: 0 })
  const offset = page.revision === revision ? page.offset : 0
  const [detail, setDetail] = useState<(NodeEvidenceState & { node: GraphNode; offset: number; total: number }) | null>(null)
  const [error, setError] = useState('')
  const [attempt, setAttempt] = useState(0)
  const panel = useRef<HTMLDivElement>(null)
  useEffect(() => {
    panel.current?.focus({ preventScroll: true })
    const refresh = () => setAttempt(value => value + 1)
    window.addEventListener('lumin-assets-updated', refresh)
    return () => window.removeEventListener('lumin-assets-updated', refresh)
  }, [])
  useEffect(() => {
    const controller = new AbortController()
    apiJson<NodeDetail>(`/api/graph/node/${encodeURIComponent(node.id)}?evidence_offset=${offset}&evidence_limit=${pageSize}`, { workspaceId, signal: controller.signal })
      .then(data => {
        if (controller.signal.aborted) return
        setError('')
        setDetail({ nodeId: node.id, version: revision, node: data, evidence: data.evidence, offset, total: data.evidence_total })
      })
      .catch(cause => { if (!controller.signal.aborted) setError(errorMessage(cause)) })
    return () => controller.abort()
  }, [workspaceId, node.id, revision, offset, attempt])
  const current = detail?.version === revision ? detail : null
  const loadedPage = current?.offset === offset ? current : null
  const richNode = current && !onUpdateNode ? current.node : node
  const total = current?.total ?? 0
  const navigation = (total > pageSize || offset > 0) && <nav className="evidence-pages" aria-label="Source reference pages">
    <span role="status">{offset < total ? `${offset + 1}–${Math.min(offset + pageSize, total)} of ` : ''}{total} source references</span>
    {offset > 0 && <button onClick={() => setPage({ revision, offset: Math.max(0, offset - pageSize) })}>Previous sources</button>}
    {offset + pageSize < total && <button onClick={() => setPage({ revision, offset: offset + pageSize })}>Next sources</button>}
  </nav>
  return <div ref={panel} className="graph-node-inspector" tabIndex={-1} aria-label={node.name}>
    {error && <p role="alert" className="workspace-notice">{error}<button onClick={() => { setError(''); setAttempt(value => value + 1) }}>Retry</button></p>}
    <NodeDetailPanel node={richNode} allNodes={graph.nodes} edges={graph.edges}
      evidence={evidenceForNode(loadedPage, node.id, revision)} evidenceLoading={!loadedPage && !error} evidenceNavigation={navigation} onClose={onClose} editMode={!!onUpdateNode}
      onUpdateNode={onUpdateNode}
      onDeleteNode={id => { applyGraphOps([{ op: 'delete_node', id }]).then(onClose).catch(cause => setError(errorMessage(cause))) }}
      onDeleteEdge={(source, relation, target) => { applyGraphOps([{ op: 'delete_edge', source, relation, target }]).catch(cause => setError(errorMessage(cause))) }}
    />
  </div>
}
