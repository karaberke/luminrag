import type Sigma from 'sigma'
import type { Coordinates } from 'sigma/types'
import type { GraphEdge, GraphNode } from '../../types'
import { fitGraphBounds } from '../../utils/graphViewport'
import type { ExplorerPage } from './useExplorerPage'

interface BranchNode extends Coordinates, Pick<GraphNode, 'id' | 'name' | 'node_type'> {
  radius: number
}

export interface BranchScene {
  nodes: Map<string, BranchNode>
  edges: Map<string, GraphEdge>
  parents: Set<string>
}

export function projection(sigma: Sigma) {
  const override = { cameraState: sigma.getCamera().getState() }
  const origin = sigma.graphToViewport({ x: 0, y: 0 }, override)
  const scale = sigma.graphToViewport({ x: 1, y: 0 }, override).x - origin.x
  return { ...origin, scale }
}

function mapControls(sigma: Sigma) {
  const container = sigma.getContainer()
  const control = container.parentElement?.querySelector('.topic-map-controls')?.getBoundingClientRect()
  const stage = container.getBoundingClientRect()
  return (x: number, y: number, padding = 0) => !!control &&
    x + stage.left + padding >= control.left && x + stage.left - padding <= control.right &&
    y + stage.top + padding >= control.top && y + stage.top - padding <= control.bottom
}

// Rotation is disabled on the topic map. Project its fixed roots into a screen-space
// occupancy grid only when the viewport changes, then reuse it across expansions.
class Occupancy {
  private cached?: { key: string; density: Float32Array }

  placement(sigma: Sigma, visible: Iterable<BranchNode>, overControls: ReturnType<typeof mapControls>) {
    const { width, height } = sigma.getDimensions()
    const { x, y, scale } = projection(sigma)
    const cell = 12
    const cols = Math.ceil(width / cell), rows = Math.ceil(height / cell)
    const bucket = (px: number, py: number) =>
      Math.min(rows - 1, Math.max(0, Math.floor(py / cell))) * cols +
      Math.min(cols - 1, Math.max(0, Math.floor(px / cell)))
    // Nearby cells contribute too. A node immediately across a cell boundary
    // should cost as much as a node at the same distance inside this cell.
    const mark = (grid: Float32Array, px: number, py: number, clearance: number) => {
      const left = Math.max(0, Math.floor((px - clearance) / cell))
      const right = Math.min(cols - 1, Math.floor((px + clearance) / cell))
      const top = Math.max(0, Math.floor((py - clearance) / cell))
      const bottom = Math.min(rows - 1, Math.floor((py + clearance) / cell))
      for (let row = top; row <= bottom; row++) {
        const dy = (row + .5) * cell - py
        for (let col = left; col <= right; col++) {
          const dx = (col + .5) * cell - px
          const distance = (dx * dx + dy * dy) / (clearance * clearance)
          if (distance < 1) grid[row * cols + col] += (1 - distance) ** 2
        }
      }
    }
    const key = [x, y, scale, width, height].join('/')
    if (this.cached?.key !== key) {
      const density = new Float32Array(cols * rows)
      sigma.getGraph().forEachNode((_id, attrs) => {
        mark(density, x + attrs.x * scale, y - attrs.y * scale, Math.min(42, 18 + sigma.scaleSize(attrs.size)))
      })
      this.cached = { key, density }
    }
    const density = this.cached.density.slice()
    for (const node of visible) mark(density, x + node.x * scale, y - node.y * scale, 32)

    return (anchor: Coordinates, index: number, count: number) => {
      const parent = { x: x + scale * anchor.x, y: y - scale * anchor.y }
      const radius = Math.max(50, Math.min(180, Math.min(width, height) * .25))
      const preferred = 2 * Math.PI * index / count - Math.PI / 2
      let best = parent, lowest = Infinity
      for (const distance of [radius, radius * .72, radius * 1.35, radius * 1.8]) {
        for (let step = 0; step < 24; step++) {
          const turn = step * Math.PI / 12
          const px = parent.x + distance * Math.cos(preferred + turn)
          const py = parent.y + distance * Math.sin(preferred + turn)
          const overflow = Math.max(0, 14 - px, px + 14 - width, 14 - py, py + 24 - height)
          const obstruction = overflow || overControls(px, py, 14) ? 1e6 + 100 * overflow : 0
          const cost = obstruction + 180 * Math.min(100, density[bucket(px, py)]) +
            Math.abs(distance - radius) / 6 + 4 * (1 - Math.cos(turn))
          if (cost < lowest) { lowest = cost; best = { x: px, y: py } }
        }
      }
      mark(density, best.x, best.y, 36)
      return { x: (best.x - x) / scale, y: (y - best.y) / scale }
    }
  }
}

export class TopicBranches {
  scene: BranchScene = { nodes: new Map(), edges: new Map(), parents: new Set() }
  private pages?: readonly ExplorerPage[]
  private occupancy = new Occupancy()
  private fittedBounds: ReturnType<Sigma['getCustomBBox']> = null

  initializeViewport(sigma: Sigma) {
    if (sigma.getCustomBBox()) return
    // React Sigma recreates its renderer when the theme or font size changes.
    // It retains the camera, so restore that camera's original coordinate extent.
    if (this.fittedBounds) {
      sigma.setCustomBBox(this.fittedBounds)
      sigma.refresh({ partialGraph: {} })
    } else this.fit(sigma)
  }

  fit(sigma: Sigma) {
    fitGraphBounds(sigma, { animate: false, extraPoints: this.scene.nodes.values() })
    this.fittedBounds = sigma.getCustomBBox()
  }

  sync(sigma: Sigma, pages: readonly ExplorerPage[]) {
    if (this.pages === pages) return this.scene
    const graph = sigma.getGraph()
    const nodes = new Map<string, BranchNode>()
    const parents = new Set<string>()
    const edges = new Map<string, GraphEdge>()
    const rootPosition = (node: GraphNode): BranchNode | undefined => {
      if (!graph.hasNode(node.id)) return
      const { x, y, size } = graph.getNodeAttributes(node.id)
      return { ...node, node_type: 'topic', x, y, radius: size }
    }
    const overControls = mapControls(sigma)
    let place: ReturnType<Occupancy['placement']> | undefined
    for (const page of pages) {
      const [parent, ...items] = page.nodes
      if (!parent) continue
      const anchor = nodes.get(parent.id) ?? rootPosition(parent)
      // A refreshed workspace can lose a root while an older branch is still cached.
      if (!anchor) continue
      nodes.set(parent.id, anchor)
      if (!this.scene.parents.has(parent.id)) {
        const { width, height } = sigma.getDimensions()
        const { x, y } = sigma.graphToViewport(anchor, { cameraState: sigma.getCamera().getState() })
        if (x < 0 || x > width || y < 0 || y > height || overControls(x, y)) {
          sigma.getCamera().setState(sigma.graphToFramedGraph(anchor))
          place = undefined
        }
      }
      parents.add(parent.id)
      items.forEach((child, index) => {
        if (nodes.has(child.id)) return
        let node = this.scene.nodes.get(child.id) ?? rootPosition(child)
        if (!node) {
          place ??= this.occupancy.placement(sigma, this.scene.nodes.values(), overControls)
          const point = place(anchor, index, items.length)
          node = { ...child, ...point, radius: child.node_type === 'subtopic' ? 6 : 4.5 }
        }
        nodes.set(child.id, node)
      })
      for (const edge of page.edges) {
        if (nodes.has(edge.source) && nodes.has(edge.target)) edges.set(edge.id, edge)
      }
    }
    this.pages = pages
    this.scene = { nodes, edges, parents }
    return this.scene
  }
}
