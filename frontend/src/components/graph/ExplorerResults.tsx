import { lazy, useEffect, useRef, useState, type ReactNode } from 'react'
import type { GraphNode } from '../../types'
import RichText, { MathLabel } from '../LazyRichText'
import LazyView from '../LazyView'
import SimpleMap from './SimpleMap'
import type { ExplorerPage, ExplorerView } from './useExplorerPage'

const ExplorerCanvas = lazy(() => import('./ExplorerCanvas'))

const nouns: Record<ExplorerView['view'], string> = {
  topics: 'topic', topic: 'child concept', search: 'matching concept', concept: 'connection', answer: 'answer concept',
}

interface Props {
  page: ExplorerPage
  view: ExplorerView
  readingSize: number
  header: ReactNode
  footer: ReactNode
  onSelect: (node: GraphNode) => void
  onPickAnswer?: () => void
  onViewDetails: (node: GraphNode) => void
  detailsLabel?: (node: GraphNode) => string
  onViewConnections: (node: GraphNode) => void
}

export default function ExplorerResults({ page, view, header, footer, readingSize, onSelect, onPickAnswer, onViewDetails, detailsLabel, onViewConnections }: Props) {
  const focus = 'node_id' in view ? page.nodes[0] : undefined
  const [pickedId, setPickedId] = useState<string | null>(null)
  const pickedHeading = useRef<HTMLHeadingElement>(null)
  const isAnswer = view.view === 'answer'
  const active = focus ?? (isAnswer ? page.nodes.find(node => node.id === pickedId) : undefined)
  const entries = focus ? page.nodes.slice(1) : page.nodes
  const range = entries.length ? `${page.offset + 1}–${page.offset + entries.length} of ` : ''
  const unit = nouns[view.view] + (page.total === 1 ? '' : 's')
  function pick(node: GraphNode) {
    if (isAnswer) {
      onPickAnswer?.()
      setPickedId(node.id)
    } else if (node.id === focus?.id) onViewDetails(node)
    else onSelect(node)
  }
  useEffect(() => { pickedHeading.current?.focus() }, [pickedId])
  const list = <>
    {active && <div className="explorer-focus">
      {isAnswer && <h4 ref={pickedHeading} tabIndex={-1}><MathLabel text={active.name} /></h4>}
      {active.summary && <RichText text={active.summary} className="explorer-summary" />}
      <button type="button" className="explorer-link" onClick={() => onViewDetails(active)}>{detailsLabel?.(active) ?? 'Sources and details'}</button>
      {(view.view === 'topic' || isAnswer) && <button type="button" className="explorer-link" onClick={() => onViewConnections(active)}>Explore connections</button>}
    </div>}
    {focus && <h4>{view.view === 'topic' ? 'Child concepts' : 'Connections'}</h4>}
    <p className="explorer-meta" role="status">{isAnswer && !page.total ? 'No graph evidence for this answer.'
      : `${range}${page.total.toLocaleString()} ${unit}${!entries.length && page.offset > 0 ? ' · Page empty' : ''}`}</p>
    <ul className="explorer-list">
      {entries.map(node => {
        const count = page.child_counts[node.id]
        return <li key={node.id}><button type="button" aria-pressed={isAnswer ? node.id === pickedId : undefined} onClick={() => pick(node)}>
          <span><MathLabel text={node.name} /></span>
          <small>{typeof count === 'number' ? `${count.toLocaleString()} ${count === 1 ? 'child' : 'children'}` : node.node_type}</small>
        </button></li>
      })}
    </ul>
    {footer}
  </>
  if ((!focus && !isAnswer) || !page.nodes.length) return <>{header}{list}</>
  return <div className="graph-map-layout graph-map-layout--focused">
    <div className="graph-map-heading">{header}</div>
    <section className="graph-map-pane" aria-label={isAnswer ? 'Answer graph' : 'Concept map'}>
      <LazyView loading={<p role="status">Opening map…</p>}
        fallback={<SimpleMap page={page} focusId={active?.id} onSelect={pick} />}>
        <ExplorerCanvas data={page} focusId={active?.id} readingSize={readingSize} onSelect={id => {
          const node = page.nodes.find(item => item.id === id)
          if (node) pick(node)
        }} />
      </LazyView>
      {page.edges.length < page.edge_total && <p className="explorer-meta">Showing {page.edges.length} of {page.edge_total} links on this page.</p>}
    </section>
    <div className="graph-map-sidebar">{list}</div>
  </div>
}
