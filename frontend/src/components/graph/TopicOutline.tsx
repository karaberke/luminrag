import { useId, type ReactNode } from 'react'
import { MathLabel } from '../LazyRichText'
import type { TopicExpansion, TopicNode } from './topicExpansion'
import { PAGE_SIZE, type ExplorerPage } from './useExplorerPage'

interface Props {
  page?: ExplorerPage
  expansion: TopicExpansion
  onSelect: (node: TopicNode) => void
  onPage: (id: string, offset: number) => void
  onOpen: (id: string) => void
}

export default function TopicOutline({ page, expansion, onSelect, onPage, onOpen }: Props) {
  const prefix = useId()
  const roots = page?.nodes ?? []
  const pinned = expansion.pinnedRoots(roots)

  function row(node: TopicNode, count?: number, parent?: string): ReactNode {
    const branch = expansion.open.get(node.id)
    const expandable = node.node_type === 'topic' || node.node_type === 'subtopic'
    const ownsBranch = parent === undefined ||
      (node.node_type === 'subtopic' && expansion.nodes.get(node.id)?.parent?.id === parent)
    const bodyId = prefix + encodeURIComponent(node.id)
    const result = branch?.page
    const total = result?.total ?? count
    const children = result?.children ?? []
    const loading = branch && !branch.error && branch.offset !== result?.offset
    return <li key={node.id}>
      <button type="button" className="topic-outline-row" onClick={() => onSelect(node)}
        aria-expanded={expandable ? !!branch : undefined} aria-controls={branch ? bodyId : undefined}>
        <span><MathLabel text={node.name} /></span>
        <small>{total !== undefined ? `${total.toLocaleString()} ${total === 1 ? 'child' : 'children'}` : node.node_type}</small>
      </button>
      {branch && ownsBranch && <div id={bodyId} className="topic-branch">
        <button type="button" className="explorer-link" onClick={() => onOpen(node.id)}>Open topic</button>
        {loading && <p role="status" className="explorer-meta">Loading children…</p>}
        {branch.error && <p role="alert">{branch.error} <button className="explorer-link" onClick={() => onPage(node.id, branch.offset)}>Retry</button></p>}
        {result && <>
          <p role="status" className="explorer-meta">{children.length
            ? `${result.offset + 1}–${result.offset + children.length} of ${result.total.toLocaleString()} child ${result.total === 1 ? 'concept' : 'concepts'}`
            : result.total === 0 ? 'No child concepts.' : 'No children on this page.'}</p>
          <ul>{children.map(child => row(child, result.child_counts[child.id], node.id))}</ul>
          {(result.offset > 0 || result.has_more) && <div className="explorer-pages">
            {result.offset > 0 && <button type="button" disabled={loading} className="explorer-link"
              onClick={() => onPage(node.id, Math.max(0, result.offset - PAGE_SIZE))}>Previous children</button>}
            {result.has_more && <button type="button" disabled={loading} className="explorer-link"
              onClick={() => onPage(node.id, result.offset + PAGE_SIZE)}>Next children</button>}
          </div>}
        </>}
      </div>}
    </li>
  }

  return <>
    {pinned.length > 0 && <><h4>Expanded topics</h4><ul className="explorer-list topic-outline">
      {pinned.map(({ node }) => row(node))}
    </ul></>}
    {page && <>
      <p className="explorer-meta" role="status">{roots.length ? `${page.offset + 1}–${page.offset + roots.length} of ` : ''}
        {page.total.toLocaleString()} {page.total === 1 ? 'topic' : 'topics'}{!roots.length && page.offset > 0 ? ' · Page empty' : ''}</p>
      <ul className="explorer-list topic-outline">{roots.map(node => row(node, page.child_counts[node.id]))}</ul>
    </>}
  </>
}
