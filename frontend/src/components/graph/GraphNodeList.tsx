import { useMemo, useState } from 'react'
import type { GraphNode } from '../../types'
import { MathLabel } from '../LazyRichText'

interface Props {
  nodes: GraphNode[]
  selectedId: string | null
  connectFrom: string | null
  onChoose: (node: GraphNode) => void
  onClose: () => void
}

export default function GraphNodeList({ nodes, selectedId, connectFrom, onChoose, onClose }: Props) {
  const [search, setSearch] = useState('')
  const [limit, setLimit] = useState(50)
  const matches = useMemo(() => {
    const query = search.trim().toLocaleLowerCase()
    return nodes.filter((node) => node.id !== connectFrom && node.name.toLocaleLowerCase().includes(query))
  }, [nodes, search, connectFrom])

  return <section className="graph-browser" aria-label={connectFrom ? 'Choose a connection target' : 'Browse nodes'}>
    <div className="graph-row">
      <h3>{connectFrom ? 'Connect to a node' : 'Browse nodes'}</h3>
      <button type="button" className="graph-button graph-trailing" onClick={onClose}>{connectFrom ? 'Cancel' : 'Close list'}</button>
    </div>
    <input autoFocus type="search" aria-label="Find a node" placeholder="Find a node…" value={search}
      onChange={(event) => { setSearch(event.target.value); setLimit(50) }} />
    <div className="graph-browser-results">
      <ul>{matches.slice(0, limit).map((node) => <li key={node.id}>
        <button type="button" aria-current={selectedId === node.id || undefined} onClick={() => onChoose(node)}>
          <span><MathLabel text={node.name} /></span><small>{node.node_type}</small>
        </button>
      </li>)}</ul>
      {matches.length === 0 && <p role="status">No matching nodes.</p>}
      {matches.length > limit && <button type="button" className="graph-button" onClick={() => setLimit(limit + 50)}>Show more nodes</button>}
    </div>
  </section>
}
