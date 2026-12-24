import { lazy, useEffect, useState, type ReactNode } from 'react'
import { errorMessage } from '../../utils/api'
import LazyView from '../LazyView'
import SimpleMap from './SimpleMap'
import TopicOutline from './TopicOutline'
import { useTopicBranches } from './useTopicBranches'
import type { TopicNode } from './topicExpansion'
import type { ExplorerPage, ExplorerSource } from './useExplorerPage'

const TopicMap = lazy(() => import('./TopicMap'))

export interface TopicMapData {
  nodes: { id: string; name: string }[]
  edges: [number, number][]
}

interface Props {
  source: ExplorerSource
  visible: boolean
  heading: ReactNode
  children: ReactNode
  readingSize: number
  page?: ExplorerPage
  onToggleBranch?: () => void
  onOpenTopic: (id: string) => void
  onOpenConcept: (id: string) => void
}

export default function TopicOverview({ source, visible, readingSize, page, heading, children, onToggleBranch, onOpenTopic, onOpenConcept }: Props) {
  const [data, setData] = useState<TopicMapData | null>(null)
  const [error, setError] = useState('')
  const { expansion, toggle, showPage } = useTopicBranches(source)
  useEffect(() => {
    if (!visible || data || error) return
    const controller = new AbortController()
    source.topics(controller.signal)
      .then(map => { if (!controller.signal.aborted) setData(map) })
      .catch(cause => { if (!controller.signal.aborted) setError(errorMessage(cause)) })
    return () => controller.abort()
  }, [source, visible, data, error])

  function select(node: TopicNode) {
    if (node.node_type === 'topic' || node.node_type === 'subtopic') {
      onToggleBranch?.()
      toggle(node)
    } else onOpenConcept(node.id)
  }

  return <div className="topic-workspace graph-map-layout" hidden={!visible}>
    {data?.nodes.length !== 0 && <section aria-label="Topic map" className="topic-overview graph-map-pane">
      {error ? <p role="alert">Could not load the topic map. {error} <button className="explorer-link" onClick={() => setError('')}>Retry</button></p>
        : data ? <>
          <LazyView loading={<p role="status">Opening topic map…</p>} fallback={page && <>
            <SimpleMap page={page} topics={data} expansion={expansion} onSelect={select} />
            {page.nodes.length < data.nodes.length && <p className="explorer-meta">The map shows topics on this page.</p>}
          </>}>
            <TopicMap data={data} expansion={expansion} readingSize={readingSize} onSelect={select} />
          </LazyView>
          <p className="explorer-meta">{data.nodes.length.toLocaleString()} {data.nodes.length === 1 ? 'topic' : 'topics'} · {data.edges.length.toLocaleString()} direct topic {data.edges.length === 1 ? 'link' : 'links'}</p>
        </> : <p role="status">Loading topic map…</p>}
    </section>}
    {visible && <div className="topic-outline-panel graph-map-sidebar">
      {heading}
      <TopicOutline page={page} expansion={expansion} onSelect={select} onOpen={onOpenTopic} onPage={showPage} />
      {children}
    </div>}
  </div>
}
