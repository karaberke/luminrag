import type { GraphNode } from '../../types'
import { MathLabel } from '../LazyRichText'
import type { TopicMapData } from './TopicOverview'
import type { TopicExpansion } from './topicExpansion'
import type { ExplorerPage } from './useExplorerPage'
import './simpleMap.css'

interface Props {
  page: ExplorerPage
  onSelect: (node: GraphNode) => void
  focusId?: string
  topics?: TopicMapData
  expansion?: TopicExpansion
}

// The paginated topic response omits edges. Keep only links between the visible roots.
function topicLinks(topics: TopicMapData, visible: Set<string>) {
  const links = []
  for (const [a, b] of topics.edges) {
    const source = topics.nodes[a]?.id, target = topics.nodes[b]?.id
    if (source && target && visible.has(source) && visible.has(target)) links.push({ source, target })
  }
  return links
}

// This stays in the explorer bundle so a failed renderer download still leaves a working map.
export default function SimpleMap({ page, focusId, topics, expansion, onSelect }: Props) {
  const { nodes } = page
  const centered = nodes.length > 2 ? focusId : undefined
  const count = nodes.length - (centered ? 1 : 0)
  const links = topics ? topicLinks(topics, new Set(nodes.map(node => node.id))) : page.edges
  let index = 0
  const positions = new Map(nodes.map(node => {
    if (count === 1 || node.id === centered) return [node.id, { x: 50, y: 50 }]
    const angle = 2 * Math.PI * index++ / count - (count === 2 ? 0 : Math.PI / 2)
    const radius = count === 2 && !centered ? 26 : count <= 5 ? 34 : 38
    return [node.id, { x: 50 + radius * Math.cos(angle), y: 50 + radius * Math.sin(angle) }]
  }))

  return <div className="simple-map" role="group" aria-label="Simple map of this page">
    <div className="simple-map-stage" data-dense={count > 6 || undefined} data-pair={nodes.length === 2 || undefined}>
      <svg aria-hidden="true" width="100%" height="100%">
        {links.map(({ source, target }, i) => {
          const start = positions.get(source), end = positions.get(target)
          return start && end && <line key={i} x1={start.x + '%'} y1={start.y + '%'} x2={end.x + '%'} y2={end.y + '%'} />
        })}
      </svg>
      {nodes.map(node => {
        const position = positions.get(node.id)!
        return <button key={node.id} type="button" title={node.name}
          style={{ left: position.x + '%', top: position.y + '%' }}
          aria-current={focusId === node.id || undefined} aria-expanded={expansion?.open.has(node.id)}
          onClick={() => onSelect(node)}>
          <span><MathLabel text={node.name} /></span>
        </button>
      })}
    </div>
  </div>
}
