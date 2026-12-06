import { UndirectedGraph } from 'graphology'
import forceAtlas2 from 'graphology-layout-forceatlas2'

interface LayoutRequest {
  positions: Float32Array<ArrayBuffer>
  edges: Uint32Array
}

// A breadth-first seed puts linked topics close together before repulsion starts.
// Shorter edges also reduce the pixels a dense map repaints on every pan.
function seedByNeighborhood(graph: UndirectedGraph, linked: Uint8Array) {
  const seen = new Uint8Array(linked.length)
  const queue = new Uint32Array(graph.order)
  const width = Math.ceil(Math.sqrt(graph.order))
  let head = 0, tail = 0
  function enqueue(id: string) {
    const index = Number(id)
    if (seen[index]) return
    seen[index] = 1
    queue[tail++] = index
  }
  graph.forEachNode(root => {
    if (seen[Number(root)]) return
    enqueue(root)
    while (head < tail) {
      const id = queue[head]
      const row = Math.floor(head / width)
      const column = head % width
      graph.mergeNodeAttributes(id, {
        x: (row % 2 ? width - 1 - column : column) - width / 2,
        y: row - width / 2,
      })
      graph.forEachNeighbor(id, enqueue)
      head++
    }
  })
}

// Give connected topics a readable core. Without this, repulsion from isolated
// topics can compress a small connected component into a single dot at Fit.
function placeIsolatedTopics(positions: Float32Array, linked: Uint8Array, linkedCount: number) {
  const total = linked.length
  if (total === linkedCount) return
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity
  for (let i = 0; i < total; i++) {
    if (!linked[i]) continue
    const x = positions[2 * i], y = positions[2 * i + 1]
    minX = Math.min(minX, x); maxX = Math.max(maxX, x)
    minY = Math.min(minY, y); maxY = Math.max(maxY, y)
  }
  const cx = (minX + maxX) / 2, cy = (minY + maxY) / 2
  let extent = 0
  for (let i = 0; i < total; i++) {
    if (linked[i]) extent = Math.max(extent, Math.hypot(positions[2 * i] - cx, positions[2 * i + 1] - cy))
  }
  const coreRadius = Math.max(.48, .85 * Math.sqrt(linkedCount / total))
  const scale = coreRadius / (extent || 1)
  const innerRadius = coreRadius + .12
  const goldenAngle = Math.PI * (3 - Math.sqrt(5))
  let orphan = 0
  for (let i = 0; i < total; i++) {
    if (linked[i]) {
      positions[2 * i] = (positions[2 * i] - cx) * scale
      positions[2 * i + 1] = (positions[2 * i + 1] - cy) * scale
    } else {
      const fraction = (orphan + .5) / (total - linkedCount)
      const radius = Math.sqrt(innerRadius ** 2 + fraction * (1 - innerRadius ** 2))
      positions[2 * i] = radius * Math.cos(orphan * goldenAngle)
      positions[2 * i + 1] = radius * Math.sin(orphan * goldenAngle)
      orphan++
    }
  }
}

// Use numeric indices here so the layout worker never needs labels or source metadata.
self.onmessage = ({ data }: MessageEvent<LayoutRequest>) => {
  const { positions, edges } = data
  const graph = new UndirectedGraph()
  const linked = new Uint8Array(positions.length / 2)
  for (const index of edges) linked[index] = 1
  linked.forEach((present, i) => {
    if (present) graph.addNode(i, { x: positions[2 * i], y: positions[2 * i + 1] })
  })
  for (let i = 0; i < edges.length; i += 2) graph.addEdge(edges[i], edges[i + 1])
  const large = graph.order >= 2000
  if (large) seedByNeighborhood(graph, linked)
  forceAtlas2.assign(graph, {
    iterations: graph.order <= 500 ? 80 : 20,
    settings: { ...forceAtlas2.inferSettings(graph), barnesHutOptimize: graph.order > 250, barnesHutTheta: large ? 1 : .5 },
  })
  graph.forEachNode((key, { x, y }) => {
    const i = Number(key) * 2
    positions[i] = x
    positions[i + 1] = y
  })
  placeIsolatedTopics(positions, linked, graph.order)
  self.postMessage(positions, { transfer: [positions.buffer] })
}
