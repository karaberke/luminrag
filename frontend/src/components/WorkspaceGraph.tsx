import { lazy, Suspense, useEffect, useRef, useState } from 'react'
import type { GraphData, GraphNode } from '../types'
import type { GraphTab } from '../utils/graph'
import GraphExplorer from './GraphExplorer'
import GraphNodeInspector from './graph/GraphNodeInspector'
import './graph/graphPanel.css'

const WorkspaceGraphEditor = lazy(() => import('./graph/WorkspaceGraphEditor'))

interface Props {
  workspaceId: string
  revision: number
  answerIds: readonly string[]
  scope: GraphTab
  onScopeChange: (scope: GraphTab) => void
  readingSize: number
  active: boolean
  maximized: boolean
  fullscreen: boolean
  onClose: () => void
  onMaximize: () => void
  onFullscreen: () => void
}

export default function WorkspaceGraph({ workspaceId, revision, answerIds, scope, onScopeChange, readingSize, active, maximized, fullscreen, onClose, onMaximize, onFullscreen }: Props) {
  const [editing, setEditing] = useState(false)
  const [selection, setSelection] = useState<{ node: GraphNode; graph: GraphData; revision: number } | null>(null)
  const back = useRef<HTMLButtonElement>(null)
  const options = useRef<HTMLDetailsElement>(null)
  function closeOptions() {
    if (!options.current) return
    options.current.open = false
    options.current.querySelector('summary')?.focus()
  }
  useEffect(() => { if (!editing) back.current?.focus({ preventScroll: true }) }, [editing])
  if (editing) return <Suspense fallback={<p role="status">Opening graph editor…</p>}>
    <WorkspaceGraphEditor workspaceId={workspaceId} active={active} revision={revision} readingSize={readingSize} answerIds={answerIds}
      maximized={maximized} fullscreen={fullscreen} onMaximize={onMaximize} onFullscreen={onFullscreen}
      onDone={() => setEditing(false)} onClose={onClose} />
  </Suspense>
  return <>
    <header className="graph-header">
      <button ref={back} className="graph-button" onClick={onClose} aria-label="Back to conversation">‹ Back</button>
      <h2>Knowledge graph</h2>
      <details ref={options} className="graph-options graph-trailing" onKeyDown={event => {
        if (event.key === 'Escape') closeOptions()
      }} onBlur={event => {
        if (event.relatedTarget && !event.currentTarget.contains(event.relatedTarget)) event.currentTarget.open = false
      }}>
        <summary className="graph-button" aria-label="Graph options">More</summary>
        <div className="graph-options-body" onClick={closeOptions}>
          <button onClick={() => { setSelection(null); setEditing(true) }}>Edit full graph</button>
          {!fullscreen && <button className="graph-widen" onClick={onMaximize}>{maximized ? 'Narrow panel' : 'Widen panel'}</button>}
          <button className="graph-widen" onClick={onFullscreen}>{fullscreen ? 'Show beside conversation' : 'Full screen'}</button>
        </div>
      </details>
    </header>
    <GraphExplorer workspaceId={workspaceId} revision={revision} answerIds={answerIds} scope={scope}
      onScopeChange={next => { setSelection(null); onScopeChange(next) }} onNavigate={() => setSelection(null)} readingSize={readingSize}
      onViewDetails={(node, graph) => setSelection({ node, graph, revision })} />
    {selection?.revision === revision && <GraphNodeInspector key={selection.node.id} workspaceId={workspaceId}
      node={selection.node} graph={selection.graph} revision={revision} onClose={() => setSelection(null)} />}
  </>
}
