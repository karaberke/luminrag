import { useEffect, useMemo, useRef, useState } from 'react'
import type { GraphData, GraphNode } from '../types'
import type { GraphTab } from '../utils/graph'
import { MathLabel } from './LazyRichText'
import ExplorerResults from './graph/ExplorerResults'
import TopicOverview from './graph/TopicOverview'
import { PAGE_SIZE, useExplorerPage, workspaceExplorer, type ExplorerSource, type ExplorerView } from './graph/useExplorerPage'
import './graph/explorer.css'

interface Props {
  source: ExplorerSource
  revision: number
  readingSize: number
  answerIds: readonly string[]
  scope: GraphTab
  onScopeChange: (scope: GraphTab) => void
  onNavigate?: () => void
  onViewDetails: (node: GraphNode, slice: GraphData) => void
  detailsLabel?: (node: GraphNode) => string
}

interface Location { view: ExplorerView; offset: number }

function sectionTitle(view: ExplorerView, focus?: GraphNode) {
  switch (view.view) {
    case 'topics': return 'Topics'
    case 'answer': return 'Concepts in this answer'
    case 'search': return view.query ? `Results for “${view.query}”` : 'All concepts'
    default: return focus ? <MathLabel text={focus.name} /> : 'Concept'
  }
}

interface ReaderProps extends Pick<Props, 'source' | 'revision' | 'readingSize' | 'onViewDetails' | 'onNavigate' | 'detailsLabel'> {
  initialView: ExplorerView
  hasAnswer: boolean
  changeScope: (scope: GraphTab, nodeId?: string) => void
}

function ExplorerReader({ source, revision, readingSize, onViewDetails, detailsLabel, onNavigate, initialView, hasAnswer, changeScope }: ReaderProps) {
  const [history, setHistory] = useState<Location[]>(() => {
    const entry = { view: initialView, offset: 0 }
    return initialView.view === 'concept' ? [{ view: { view: 'topics' }, offset: 0 }, entry] : [entry]
  })
  const { view, offset } = history[history.length - 1]
  const { page, error, retry } = useExplorerPage(source, revision, view, offset)
  const heading = useRef<HTMLHeadingElement>(null)
  const focusAfterLoad = useRef(initialView.view === 'concept')
  const focus = 'node_id' in view ? page?.nodes[0] : undefined

  function beginNavigation() {
    onNavigate?.()
    focusAfterLoad.current = true
  }
  function navigate(next: ExplorerView) {
    if (view.view === 'search' && next.view === 'search' && view.query === next.query && offset === 0) {
      heading.current?.focus()
      return
    }
    beginNavigation()
    setHistory(stack => [...stack, { view: next, offset: 0 }])
  }
  function paginate(next: number) {
    beginNavigation()
    setHistory(stack => [...stack.slice(0, -1), { view, offset: next }])
  }
  function select(node: GraphNode) {
    const drillDown = view.view === 'topic' &&
      (node.node_type === 'topic' || node.node_type === 'subtopic')
    navigate({ view: drillDown ? 'topic' : 'concept', node_id: node.id })
  }
  useEffect(() => {
    if (focusAfterLoad.current && (page || error)) {
      focusAfterLoad.current = false
      heading.current?.focus()
    }
  }, [page, error])

  const answerScope = initialView.view === 'answer'
  function showTopicOverview() {
    if (answerScope) changeScope('full')
    else {
      beginNavigation()
      setHistory([{ view: { view: 'topics' }, offset: 0 }])
    }
  }
  const header = <>
    {history.length > 1 && <button className="explorer-link" type="button" onClick={() => {
      beginNavigation()
      setHistory(stack => stack.slice(0, -1))
    }}>‹ Back</button>}
    <h3 ref={heading} tabIndex={-1}>{sectionTitle(view, focus)}</h3>
  </>
  const status = error ? <div role="alert">{error} <button type="button" className="explorer-link" onClick={retry}>Retry</button></div>
    : !page ? <p role="status">Loading concepts…</p> : null
  const footer = page && <>
    {(offset > 0 || page.has_more) && <div className="explorer-pages">
      {offset > 0 && <button type="button" className="explorer-link" onClick={() =>
        paginate(offset >= page.total ? 0 : offset - PAGE_SIZE)
      }>{offset >= page.total ? 'First page' : 'Previous page'}</button>}
      {page.has_more && <button type="button" className="explorer-link" onClick={() => paginate(offset + PAGE_SIZE)}>Show more</button>}
    </div>}
    {view.view === 'topics' && <button type="button" className="explorer-link" onClick={() => navigate({ view: 'search', query: '' })}>Browse all concepts</button>}
  </>
  return <section className="graph-explorer" aria-label="Explore concepts">
    <div className="explorer-toolbar">
      <div className="explorer-scopes" role="group" aria-label="Graph scope">
        <button type="button" aria-pressed={!answerScope} onClick={showTopicOverview}>All topics</button>
        <button type="button" aria-pressed={answerScope} disabled={!hasAnswer && !answerScope} onClick={() => changeScope('subgraph')}>This answer</button>
      </div>
      {view.view !== 'answer' && <form key={view.view === 'search' ? view.query : view.view} className="explorer-search" role="search" aria-label="Graph concepts" onSubmit={event => {
        event.preventDefault()
        const data = new FormData(event.currentTarget)
        navigate({ view: 'search', query: String(data.get('query') ?? '').trim() })
      }}>
        <input type="search" name="query" aria-label="Search all concepts" placeholder="Search all concepts" maxLength={500}
          defaultValue={view.view === 'search' ? view.query : ''} />
        <button type="submit">Search</button>
      </form>}
    </div>
    <div className={view.view === 'topics' || (view.view !== 'search' && !!page?.nodes.length) ? 'explorer-body explorer-body--map' : 'explorer-body'}>
      {initialView.view !== 'answer' && <TopicOverview key={revision} source={source} visible={view.view === 'topics'}
        readingSize={readingSize} heading={header} page={view.view === 'topics' ? page : undefined} onToggleBranch={onNavigate}
        onOpenTopic={id => navigate({ view: 'topic', node_id: id })} onOpenConcept={id => navigate({ view: 'concept', node_id: id })}>
        {status}{footer}
      </TopicOverview>}
      {view.view !== 'topics' && (page
        ? <ExplorerResults page={page} view={view} header={header} footer={footer} readingSize={readingSize}
          onSelect={select} onPickAnswer={onNavigate} detailsLabel={detailsLabel} onViewDetails={node => onViewDetails(node, page)}
          onViewConnections={node => view.view === 'answer' ? changeScope('full', node.id) : navigate({ view: 'concept', node_id: node.id })} />
        : <>{header}{status}</>)}
    </div>
  </section>
}

type ExplorerProps = Props | (Omit<Props, 'source'> & { workspaceId: string })

export default function GraphExplorer({ scope, answerIds, onScopeChange, ...props }: ExplorerProps) {
  const input = 'source' in props ? props.source : props.workspaceId
  const source = useMemo(() => typeof input === 'string' ? workspaceExplorer(input) : input, [input])
  const [entryId, setEntryId] = useState<string | null>(null)
  const initialView: ExplorerView = scope === 'subgraph' ? { view: 'answer', hops: answerIds }
    : entryId ? { view: 'concept', node_id: entryId } : { view: 'topics' }
  function changeScope(next: GraphTab, nodeId: string | null = null) {
    setEntryId(nodeId)
    onScopeChange(next)
  }
  return <ExplorerReader key={JSON.stringify([source.id, initialView])} {...props} source={source} initialView={initialView}
    hasAnswer={answerIds.length > 0} changeScope={changeScope} />
}
