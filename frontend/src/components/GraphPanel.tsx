import { lazy, Suspense, useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { useStore } from 'zustand'
import type Sigma from 'sigma'
import type { GraphData, GraphNode, GraphOp, NodeType } from '../types'
import { useTheme } from '../theme'
import { activeGraphTab, collapseGraph, duplicateSuggestionKey, graphTraceKey, hiddenGraphNodes, indexGraph, validDuplicateSuggestions, type DuplicateCandidate, type GraphTab, type GraphTabState } from '../utils/graph'
import { apiJson, errorMessage } from '../utils/api'
import { fitGraphBounds } from '../utils/graphViewport'
import GraphNodeList from './graph/GraphNodeList'
import './graph/graphPanel.css'
import ContextMenu from './graph/ContextMenu'
import type { CanvasMenu } from './graph/GraphCanvas'
import { applyGraphOps, redoGraphEdit, undoGraphEdit, useGraphStore } from './graph/useGraphStore'
const GraphCanvas = lazy(() => import('./graph/GraphCanvas'))

interface Props {
  scope?: GraphTab
  readingSize?: number
  onScopeChange?: (scope: GraphTab) => void
  onClose?: () => void
  graph: GraphData; onNodeClick: (node: GraphNode) => void; selectedNodeId: string | null
  maximized?: boolean; onMaximize?: () => void; fullscreen?: boolean; onFullscreen?: () => void
  editMode?: boolean; onEditModeChange?: (value: boolean) => void
  onAddNode?: (payload: { name: string; node_type: NodeType; body?: string; x?: number; y?: number }) => void
  onConnectNodes?: (source: string, target: string, relation: string) => void
  onViewDetails?: (id: string) => void; active?: boolean
}
const CONNECTION_TYPES = [
  { value: 'RELATED_TO', title: 'Related concepts' },
  { value: 'HAS_SUBTOPIC', title: 'Parent → subtopic' },
  { value: 'HAS_CONTENT', title: 'Parent → content' },
]
const NODE_TYPES: NodeType[] = ['topic', 'subtopic', 'content', 'note']

export default function GraphPanel({ graph, scope, readingSize = 100, onScopeChange, onClose, onNodeClick, selectedNodeId, maximized, onMaximize, fullscreen,
  onFullscreen, editMode = false, onEditModeChange, onAddNode, onConnectNodes, onViewDetails, active = true }: Props) {
  const { theme } = useTheme()
  const dark = theme === 'dark'
  const [tabState, setTab] = useState<GraphTabState>({ value: 'full', trace: '' })
  const [collapsed, setCollapsed] = useState<Set<string>>(new Set())
  const [nodeList, setNodeList] = useState<{ connectFrom: string | null } | null>(null)
  const optionsRef = useRef<HTMLDetailsElement>(null)
  const backRef = useRef<HTMLButtonElement>(null)
  const listButtonRef = useRef<HTMLButtonElement>(null)
  const connectButtonRef = useRef<HTMLButtonElement>(null)
  const [expandedAll, setExpandedAll] = useState(false)
  const [neighborMode, setNeighborMode] = useState(false)
  const [spacing, setSpacing] = useState(1)
  const [committedSpacing, setCommittedSpacing] = useState(1)
  const [layoutRevision, setLayoutRevision] = useState(0)
  const [menu, setMenu] = useState<CanvasMenu | null>(null)
  const [edge, setEdge] = useState<{ source: string; target: string } | null>(null)
  const [relation, setRelation] = useState('RELATED_TO')
  const [addForm, setAddForm] = useState(false)
  const [newName, setNewName] = useState('')
  const [newType, setNewType] = useState<NodeType>('note')
  const [duplicates, setDuplicates] = useState<DuplicateCandidate[] | null>(null)
  const [duplicatesResultKey, setDuplicatesResultKey] = useState('')
  const [error, setError] = useState<string | null>(null)
  const [promptDialog, setPromptDialog] = useState<{ title: string; value: string; submit: (value: string) => void } | null>(null)
  const rendererRef = useRef<Sigma | null>(null)
  const duplicatesRequest = useRef<AbortController | null>(null)
  const [lassoIds, setLassoIds] = useState<string[]>([])
  const busy = useGraphStore((state) => state.busy)
  const stepCount = useGraphStore((state) => state.steps.length)
  const tab = scope ?? activeGraphTab(graph, tabState)
  const redoAvailable = useStore(useGraphStore.temporal, (state) => state.futureStates.length > 0)
  const selectScope = (value: GraphTab) => {
    setTab({ value, trace: graphTraceKey(graph) })
    onScopeChange?.(value)
    setMenu(null)
  }
  const hasGraphTrace = graph.nodes.some((node) => node.highlighted)
  const index = useMemo(() => indexGraph(graph), [graph])
  const duplicatesOpen = duplicates !== null
  const duplicatesKey = useMemo(() => duplicatesOpen ? duplicateSuggestionKey(graph.nodes) : '', [duplicatesOpen, graph.nodes])
  const duplicatesLoading = duplicatesOpen && duplicatesResultKey !== duplicatesKey
  const currentDuplicates = useMemo(() => validDuplicateSuggestions(duplicates ?? [], index.nodes), [duplicates, index.nodes])
  const automaticCollapsed = useMemo(() => graph.nodes.length > 300 && !expandedAll
    ? new Set(graph.nodes.filter((node) => node.node_type === 'topic').map((node) => node.id)) : new Set<string>(), [graph.nodes, expandedAll])
  const effectiveCollapsed = useMemo(() => new Set([...automaticCollapsed, ...collapsed]), [automaticCollapsed, collapsed])
  const visible = useMemo(() => collapseGraph(graph, index, effectiveCollapsed), [graph, index, effectiveCollapsed])
  const hiddenIds = useMemo(() => {
    const shown = new Set(visible.filteredNodes.map((node) => node.id))
    return hiddenGraphNodes(graph, shown, tab)
  }, [graph, visible, tab])
  const visibleNodes = useMemo(() => graph.nodes.filter((node) => !hiddenIds.has(node.id)), [graph.nodes, hiddenIds])
  const selectedIds = useMemo(() => lassoIds.filter(id => editMode && index.nodes.has(id) && !hiddenIds.has(id)), [lassoIds, editMode, index, hiddenIds])
  // Hiding a node ends its selection, even if the same node becomes visible again.
  if (selectedIds.length !== lassoIds.length) setLassoIds(selectedIds)
  const pickedNode = selectedNodeId && !hiddenIds.has(selectedNodeId) ? index.nodes.get(selectedNodeId) : undefined
  const visibleEdgeCount = useMemo(() => graph.edges.filter((edge) => !hiddenIds.has(edge.source) && !hiddenIds.has(edge.target)).length, [graph.edges, hiddenIds])
  const run = useCallback(async (operation: () => Promise<void>) => {
    setError(null)
    try { await operation() } catch (cause) { setError(errorMessage(cause)) }
  }, [])
  const mutate = (ops: GraphOp[]) => { run(() => applyGraphOps(ops)); setMenu(null) }
  const beginConnect = useCallback((source: string, target: string) => {
    setMenu(null)
    setNodeList(null)
    setEdge({ source, target })
    setRelation('RELATED_TO')
  }, [])
  const chooseTarget = (id: string) => {
    setMenu(null)
    setEdge(null)
    setNodeList({ connectFrom: id })
  }
  const closeList = () => {
    setNodeList(null)
    const trigger = nodeList?.connectFrom ? connectButtonRef.current : listButtonRef.current
    trigger?.focus({ preventScroll: true })
  }
  const closeMenu = useCallback(() => setMenu(null), [])
  const openContext = useCallback((value: CanvasMenu) => {
    const size = rendererRef.current?.getDimensions() ?? { width: 300, height: 400 }
    setMenu({ ...value, left: Math.min(value.left, size.width - 180), top: Math.min(value.top, size.height - 260) })
  }, [])
  const clickNode = useCallback((node: GraphNode) => {
    setMenu(null)
    if (nodeList?.connectFrom) {
      if (nodeList.connectFrom !== node.id) beginConnect(nodeList.connectFrom, node.id)
      return
    }
    setNodeList(null)
    if (nodeList && onViewDetails) onViewDetails(node.id)
    else onNodeClick(node)
  }, [nodeList, beginConnect, onNodeClick, onViewDetails])
  useEffect(() => {
    const keydown = (event: KeyboardEvent) => {
      if (!active || !editMode || !(event.ctrlKey || event.metaKey) || event.key.toLowerCase() !== 'z') return
      if ((event.target as HTMLElement)?.closest('input, textarea, [contenteditable="true"]')) return
      event.preventDefault()
      run(event.shiftKey ? redoGraphEdit : undoGraphEdit)
    }
    window.addEventListener('keydown', keydown)
    return () => window.removeEventListener('keydown', keydown)
  }, [active, editMode, run])
  useEffect(() => { backRef.current?.focus({ preventScroll: true }) }, [])
  const toggleEditing = () => {
    onEditModeChange?.(!editMode)
    if (optionsRef.current) optionsRef.current.open = false
    setMenu(null)
    setAddForm(false)
    setDuplicates(null)
    if (nodeList?.connectFrom) setNodeList({ connectFrom: null })
    setEdge(null)
    setPromptDialog(null)
  }
  const button = 'graph-button'
  const menuButton = 'graph-action'
  const menuNode = menu?.node ? index.nodes.get(menu.node) : undefined
  const ask = (title: string, value: string, submit: (value: string) => void) => { setMenu(null); setPromptDialog({ title, value, submit }) }
  const toggleCollapse = (id: string) => {
    if (automaticCollapsed.has(id)) { setExpandedAll(true); setCollapsed(new Set([...automaticCollapsed].filter((key) => key !== id))) }
    else setCollapsed((previous) => { const next = new Set(previous); if (next.has(id)) next.delete(id); else next.add(id); return next })
  }
  const newNote = (linked?: GraphNode) => {
    const position = menu
    ask('Note title', 'New note', (name) => {
      const node = { id: crypto.randomUUID(), name, title: name, node_type: 'note', body: linked ? `[[${linked.name}]]` : '', x: position?.x, y: position?.y }
      mutate([{ op: 'add_node', node }])
    })
  }
  const refreshDuplicates = useCallback((key: string) => {
    duplicatesRequest.current?.abort()
    const controller = new AbortController()
    duplicatesRequest.current = controller
    apiJson<DuplicateCandidate[] | { pairs?: DuplicateCandidate[]; duplicates?: DuplicateCandidate[] }>('/api/graph/duplicates', { signal: controller.signal })
      .then((result) => { if (!controller.signal.aborted) { setDuplicates(Array.isArray(result) ? result : result.pairs ?? result.duplicates ?? []); setDuplicatesResultKey(key); setError(null) } })
      .catch((cause) => { if (!controller.signal.aborted) { setDuplicates([]); setError(errorMessage(cause)); setDuplicatesResultKey(key) } })
  }, [])
  useEffect(() => {
    if (!duplicatesOpen || !active) return
    refreshDuplicates(duplicatesKey)
    return () => duplicatesRequest.current?.abort()
  }, [duplicatesOpen, duplicatesKey, active, refreshDuplicates])
  const showDuplicates = () => { setDuplicatesResultKey(''); if (duplicatesOpen) refreshDuplicates(duplicatesKey); else setDuplicates([]) }
  const savePng = () => {
    const renderer = rendererRef.current
    if (!renderer) return
    requestAnimationFrame(() => {
      if (rendererRef.current !== renderer) return
      // WebGL's drawing buffer is cleared between frames; capture directly after drawing.
      renderer.refresh()
      renderer.getStageCanvas().toBlob((blob) => {
        if (!blob) return
        const url = URL.createObjectURL(blob), link = document.createElement('a')
        link.href = url; link.download = 'luminrag-graph.png'; link.click()
        setTimeout(() => URL.revokeObjectURL(url), 1000)
      })
    })
  }
  const closeOptions = () => {
    if (optionsRef.current) {
      optionsRef.current.open = false
      optionsRef.current.querySelector('summary')?.focus({ preventScroll: true })
    }
  }
  const collapseTopics = () => {
    if (effectiveCollapsed.size) {
      setExpandedAll(true)
      setCollapsed(new Set())
    } else {
      setCollapsed(new Set(graph.nodes.filter((node) => node.node_type === 'topic').map((node) => node.id)))
    }
    closeOptions()
  }
  const commitSpacing = () => {
    if (committedSpacing !== spacing) {
      setCommittedSpacing(spacing)
      setLayoutRevision((value) => value + 1)
    }
  }
  const addChild = (parent: GraphNode, name: string) => {
    const id = crypto.randomUUID()
    const type = parent.node_type === 'topic' ? 'subtopic' : 'content'
    mutate([
      { op: 'add_node', node: { id, name, node_type: type } },
      { op: 'add_edge', edge: { source: parent.id, target: id, relation: type === 'subtopic' ? 'HAS_SUBTOPIC' : 'HAS_CONTENT' } },
    ])
  }
  return <section className="graph-panel" aria-label="Knowledge graph">
    <header className="graph-header">
      {onClose && <button ref={backRef} type="button" aria-label="Back to conversation" className={button} onClick={onClose}>‹ Back</button>}
      <h2>Knowledge graph</h2>
      {onEditModeChange && <button type="button" className={`${button} graph-trailing`} aria-pressed={editMode} onClick={toggleEditing}>{editMode ? 'Done' : 'Edit'}</button>}
    </header>
    <div className="graph-tools">
      {(!editMode || onScopeChange) && <div className="graph-scopes" role="group" aria-label="Graph scope">
        <button type="button" aria-pressed={tab === 'full'} onClick={() => selectScope('full')}>Full graph</button>
        <button type="button" aria-pressed={tab === 'subgraph'} disabled={!hasGraphTrace && tab !== 'subgraph'} onClick={() => selectScope('subgraph')}>This answer</button>
      </div>}
      <button type="button" className={`${button} graph-trailing`} disabled={!visibleNodes.length}
        onClick={() => { if (rendererRef.current) fitGraphBounds(rendererRef.current, { preserveScale: true }) }}>Fit</button>
      <details className="graph-options" ref={optionsRef} onKeyDown={(event) => { if (event.key === 'Escape') { event.stopPropagation(); closeOptions() } }}
        onBlur={(event) => { if (event.relatedTarget && !event.currentTarget.contains(event.relatedTarget as Node)) event.currentTarget.open = false }}>
        <summary className={button} aria-label="More graph options">More</summary>
        <div className="graph-options-body">
          {onMaximize && !fullscreen && <button type="button" className="graph-widen" onClick={() => { onMaximize(); closeOptions() }}>{maximized ? 'Narrow panel' : 'Widen panel'}</button>}
          {onFullscreen && <button type="button" className="graph-widen" onClick={() => { onFullscreen(); closeOptions() }}>{fullscreen ? 'Show beside conversation' : 'Full screen'}</button>}
          <button type="button" disabled={!graph.nodes.length} onClick={collapseTopics}>{effectiveCollapsed.size ? 'Expand topics' : 'Collapse topics'}</button>
          <label>Node spacing <input type="range" aria-label="Graph spacing" min="0.3" max="3" step="0.1" value={spacing}
            onChange={(event) => setSpacing(Number(event.target.value))} onPointerUp={commitSpacing} onKeyUp={commitSpacing} onBlur={commitSpacing} /></label>
          <button type="button" disabled={!graph.nodes.length} onClick={() => { savePng(); closeOptions() }}>Export PNG</button>
        </div>
      </details>
    </div>
    {editMode && <div className="graph-row graph-editing" role="group" aria-label="Edit graph">
      <button type="button" className={button} aria-expanded={addForm} onClick={() => setAddForm(!addForm)}>Add node</button>
      <button type="button" className={button} disabled={busy || !stepCount} onClick={() => run(undoGraphEdit)}>Undo</button>
      <button type="button" className={button} disabled={busy || !redoAvailable} onClick={() => run(redoGraphEdit)}>Redo</button>
      <button type="button" className={button} disabled={!graph.nodes.length} onClick={showDuplicates}>Duplicates</button>
    </div>}
    {error && <p role="alert" className="graph-alert">{error}</p>}
    {selectedIds.length > 0 && editMode && <div className="graph-row graph-selection">
      <span>{selectedIds.length} selected</span>
      <button className={button} disabled={busy} onClick={() => { mutate(selectedIds.map((id) => ({ op: 'delete_node', id }))); setLassoIds([]) }}>Delete</button>
      <button className={button} disabled={busy || selectedIds.length < 2} onClick={() => {
        const keep = selectedIds[0]
        mutate(selectedIds.slice(1).map((drop) => ({ op: 'merge_nodes', keep, drop })))
        setLassoIds([keep])
      }}>Merge</button>
      <button className={button} onClick={() => setLassoIds([])}>Clear</button>
    </div>}
    {editMode && addForm && <form className="graph-row graph-editing" onSubmit={(event) => {
      event.preventDefault()
      if (!newName.trim()) return
      onAddNode?.({ name: newName.trim(), node_type: newType, ...(newType === 'note' ? { body: '' } : {}) })
      setNewName('')
      setAddForm(false)
    }}>
      <input autoFocus aria-label="Node name" placeholder="Node title" value={newName} onChange={(event) => setNewName(event.target.value)} />
      <select aria-label="Node type" value={newType} onChange={(event) => setNewType(event.target.value as NodeType)}>{NODE_TYPES.map((type) => <option key={type}>{type}</option>)}</select>
      <button className={button} disabled={busy || !newName.trim()}>Add</button>
    </form>}
    {pickedNode && <div className="graph-row graph-selection" aria-label={`Actions for ${pickedNode.name}`}>
      <button className={button} aria-pressed={neighborMode} onClick={() => setNeighborMode(!neighborMode)}>Neighbors</button>
      {editMode && <button ref={connectButtonRef} className={button} disabled={visibleNodes.length < 2 || busy} onClick={() => chooseTarget(pickedNode.id)}>Connect…</button>}
      <button className={button} onClick={() => setMenu({ node: pickedNode.id, top: 4, left: 4, x: pickedNode.x ?? 0, y: pickedNode.y ?? 0 })}>Node actions</button>
    </div>}
    <div className="graph-stage">
      {tab === 'subgraph' && !hasGraphTrace && graph.nodes.length > 0 &&
        <div role="status" className="graph-empty">No graph evidence for this answer. Choose Full graph to explore your materials.</div>}
      {graph.nodes.length === 0
        ? <div className="graph-empty"><p>Add materials or create your first note to start a graph.</p>
          {editMode && <button className={button} onClick={() => newNote()}>New note</button>}</div>
        : <Suspense fallback={<div className="graph-empty">Loading graph…</div>}>
          <GraphCanvas data={graph} dark={dark} labelScale={readingSize / 100} editMode={editMode} selectedNodeId={selectedNodeId} hiddenIds={hiddenIds}
            selectedIds={selectedIds} onLassoChange={setLassoIds}
            neighborMode={neighborMode && !!pickedNode} spacing={committedSpacing} layoutRevision={layoutRevision} active={active}
            onNodeClick={clickNode} onContext={openContext} onConnect={beginConnect} rendererRef={rendererRef} />
        </Suspense>}
      {nodeList && <GraphNodeList key={nodeList.connectFrom ?? 'browse'} nodes={visibleNodes} selectedId={selectedNodeId} connectFrom={nodeList.connectFrom} onChoose={clickNode} onClose={closeList} />}
      {menu && <ContextMenu left={menu.left} top={menu.top} onClose={closeMenu}>
        {menuNode ? <>
          <button className={menuButton} onClick={() => { onViewDetails?.(menuNode.id); setMenu(null) }}>View details</button>
          {menuNode.node_type === 'topic' && <button className={menuButton} onClick={() => { toggleCollapse(menuNode.id); setMenu(null) }}>{effectiveCollapsed.has(menuNode.id) ? 'Expand topic' : 'Collapse topic'}</button>}
          {editMode && <>
            <button className={menuButton} onClick={() => ask('Node name', menuNode.name, (name) => mutate([{ op: 'update_node', id: menuNode.id, updates: { name } }]))}>Rename</button>
            <label className={menuButton}>Node type <select value={menuNode.node_type} onChange={(event) => mutate([{ op: 'update_node', id: menuNode.id, updates: { node_type: event.target.value } }])}>
              {NODE_TYPES.map((type) => <option key={type}>{type}</option>)}</select></label>
            <button className={menuButton} onClick={() => ask('Child title', '', (name) => addChild(menuNode, name))}>Add child</button>
            <button className={menuButton} disabled={visibleNodes.length < 2} onClick={() => chooseTarget(menuNode.id)}>Connect to…</button>
            <button className={menuButton} onClick={() => newNote(menuNode)}>Add linked note</button>
            <button className={menuButton} onClick={() => ask('Merge into node (name or ID)', '', (target) => {
              const keep = graph.nodes.find((node) => node.id === target || node.name.toLowerCase() === target.toLowerCase())
              if (keep && keep.id !== menuNode.id) mutate([{ op: 'merge_nodes', keep: keep.id, drop: menuNode.id }])
              else setError('Choose an existing, different node.')
            })}>Merge with…</button>
            <button className={menuButton} onClick={() => mutate([{ op: 'delete_node', id: menuNode.id }])}>Delete node</button>
          </>}
        </> : editMode ? <button className={menuButton} onClick={() => newNote()}>New note here</button> : <p>Choose Edit to add a note.</p>}
      </ContextMenu>}
      {duplicates !== null && <section className="graph-browser" aria-label="Possible duplicates">
        <div className="graph-row"><h3>Possible duplicates</h3><button className={`${button} graph-trailing`} onClick={() => setDuplicates(null)}>Close</button></div>
        {duplicatesLoading ? <p role="status">Updating duplicate suggestions…</p> : currentDuplicates.length === 0 && <p>No duplicate suggestions.</p>}
        <div className="graph-browser-results">{currentDuplicates.map((pair) => <div key={JSON.stringify([pair.keep, pair.drop])} className="graph-duplicate">
          <p>{index.nodes.get(pair.keep)!.name} ↔ {index.nodes.get(pair.drop)!.name}</p>
          <small>{Math.round(pair.similarity * 100)}% similarity</small>
          <button className={button} disabled={!editMode || busy || duplicatesLoading} onClick={() => run(async () => {
            await applyGraphOps([{ op: 'merge_nodes', keep: pair.keep, drop: pair.drop }])
            setDuplicates((previous) => previous?.filter((candidate) => candidate.keep !== pair.drop && candidate.drop !== pair.drop) ?? null)
          })}>Merge</button>
        </div>)}</div>
      </section>}
      {editMode && edge && <form className="graph-connection" onSubmit={(event) => {
        event.preventDefault()
        onConnectNodes?.(edge.source, edge.target, relation)
        setEdge(null)
        connectButtonRef.current?.focus({ preventScroll: true })
      }}>
        <strong>{index.nodes.get(edge.source)?.name} {relation === 'RELATED_TO' ? '—' : '→'} {index.nodes.get(edge.target)?.name}</strong>
        <label>Connection type <select autoFocus value={relation} onChange={(event) => setRelation(event.target.value)}>
          {CONNECTION_TYPES.map(({ value, title }) => <option key={value} value={value}>{title}</option>)}</select></label>
        <div className="graph-row"><button className={button} disabled={busy}>Connect</button><button className={button} type="button" onClick={() => { setEdge(null); connectButtonRef.current?.focus() }}>Cancel</button></div>
      </form>}
    </div>
    {editMode && promptDialog && <GraphNameDialog title={promptDialog.title} initialValue={promptDialog.value} submit={promptDialog.submit} onClose={() => setPromptDialog(null)} />}
    <footer className="graph-footer">
      <button ref={listButtonRef} type="button" className={button} disabled={!visibleNodes.length} aria-expanded={nodeList !== null}
        onClick={() => { setNodeList(nodeList ? null : { connectFrom: null }); setMenu(null); setDuplicates(null); setEdge(null) }}>Browse nodes</button>
      <span>{busy ? 'Saving…' : `${visibleNodes.length} ${visibleNodes.length === 1 ? 'node' : 'nodes'} · ${visibleEdgeCount} ${visibleEdgeCount === 1 ? 'edge' : 'edges'}`}</span>
    </footer>
  </section>
}

function GraphNameDialog({ title, initialValue, submit, onClose }: {
  title: string; initialValue: string; submit: (value: string) => void; onClose: () => void
}) {
  const [value, setValue] = useState(initialValue)
  const dialog = useRef<HTMLDialogElement>(null)
  useEffect(() => {
    const element = dialog.current
    element?.showModal()
    return () => element?.close()
  }, [])
  const name = value.trim()
  return <dialog ref={dialog} aria-labelledby="graph-dialog-title" className="graph-name-dialog" onCancel={onClose}>
    <form onSubmit={(event) => {
      event.preventDefault()
      if (!name) return
      submit(name)
      onClose()
    }}>
      <h3 id="graph-dialog-title">{title}</h3>
      <input autoFocus aria-label={title} value={value} onChange={(event) => setValue(event.target.value)} />
      <div className="graph-row"><button type="submit" className="graph-button" disabled={!name}>Save</button><button type="button" className="graph-button" onClick={onClose}>Cancel</button></div>
    </form>
  </dialog>
}
