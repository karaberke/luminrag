import type Sigma from 'sigma'
import { compactGraphLabel } from './graphStyles'
import type { BranchScene, projection } from './topicBranches'

// Reserve screen space for glyphs and captions before showing additional labels.
// Hover and keyboard focus can still reveal a caption where space is tight.
export function branchLabels(sigma: Sigma, scene: BranchScene, group: SVGGElement, font: number) {
  const elements = new Map(Array.from(group.querySelectorAll<SVGGElement>('[data-node-id]'),
    element => [element.dataset.nodeId!, element]))
  const context = document.createElement('canvas').getContext('2d')
  if (context) context.font = `${font}px system-ui, sans-serif`
  const widths = new Map<string, number>()
  function textWidth(name: string) {
    let width = widths.get(name)
    if (width === undefined) {
      const label = compactGraphLabel(name)
      width = context?.measureText(label).width ?? label.length * font * .6
      widths.set(name, width)
    }
    return width + 6
  }
  const priority = (id: string) => scene.parents.has(id) ? 0 : scene.nodes.get(id)?.node_type === 'subtopic' ? 1 : 2
  const nodes = [...scene.nodes.values()].sort((a, b) => priority(a.id) - priority(b.id))

  return ({ x, y, scale }: ReturnType<typeof projection>) => {
    const { width, height } = sigma.getDimensions()
    const cell = 8, cols = Math.ceil(width / cell), rows = Math.ceil(height / cell)
    const used = new Uint8Array(cols * rows)
    function reserve(left: number, top: number, right: number, bottom: number, required: boolean) {
      if (!required && (left < 0 || top < 0 || right > width || bottom > height)) return false
      const l = Math.max(0, Math.floor(left / cell)), r = Math.min(cols, Math.ceil(right / cell))
      const t = Math.max(0, Math.floor(top / cell)), b = Math.min(rows, Math.ceil(bottom / cell))
      if (!required) {
        for (let j = t; j < b; j++) for (let i = l; i < r; i++) if (used[j * cols + i]) return false
      }
      if (r > l) for (let j = t; j < b; j++) used.fill(1, j * cols + l, j * cols + r)
      return true
    }
    const labeled = sigma.getNodeDisplayedLabels()
    for (const id of labeled) {
      const attrs = sigma.getGraph().getNodeAttributes(id)
      const px = x + scale * attrs.x, py = y - scale * attrs.y
      const radius = sigma.scaleSize(attrs.size)
      reserve(px - radius, py - radius, px + radius, py + radius, true)
      const half = textWidth(attrs.name) / 2, top = py + radius + 2
      reserve(px - half, top, px + half, top + font + 3, true)
    }
    for (const node of nodes) {
      const px = x + scale * node.x, py = y - scale * node.y
      reserve(px - 4, py - 4, px + 4, py + 4, true)
    }
    for (const node of nodes) {
      const px = x + scale * node.x, top = y - scale * node.y + node.radius + 8
      const half = textWidth(node.name) / 2
      const show = !labeled.has(node.id) && reserve(px - half, top, px + half, top + font + 3, false)
      const element = elements.get(node.id)!
      element.classList.toggle('topic-branch-caption', show)
      element.classList.toggle('topic-branch-labeled', labeled.has(node.id))
    }
  }
}
