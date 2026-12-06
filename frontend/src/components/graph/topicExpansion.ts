import type { GraphEdge, GraphNode } from '../../types'
import type { ExplorerPage } from './useExplorerPage'

export type TopicNode = Pick<GraphNode, 'id' | 'name' | 'node_type'>

export function topicChildPage({ nodes, edges, offset, total, has_more, child_counts }: ExplorerPage) {
  // A focused explorer page starts with the parent, including on later pages.
  return { children: nodes.slice(1), edges, offset, total, has_more, child_counts }
}

export type TopicChildPage = ReturnType<typeof topicChildPage>

export interface TopicBranch {
  node: TopicNode
  offset: number
  page?: TopicChildPage
  error?: string
}

interface VisibleNode {
  node: TopicNode
  parent?: { id: string; index: number; siblings: number }
}

export class TopicExpansion {
  readonly open = new Map<string, TopicBranch>()
  readonly nodes = new Map<string, VisibleNode>()
  readonly edges = new Map<string, GraphEdge>()

  constructor(candidates: ReadonlyMap<string, TopicBranch> = new Map()) {
    for (const [id, branch] of candidates) {
      if (branch.node.node_type === 'topic') this.open.set(id, branch)
    }
    // Iteration visits newly added branches in parent-first order. Shared and
    // cyclic subtopics are visited once, while each parent keeps its own edges.
    for (const [id, branch] of this.open) {
      const page = branch.page
      if (!page) continue
      if (!this.nodes.has(id)) this.nodes.set(id, { node: branch.node })
      page.children.forEach((child, index) => {
        if (!this.nodes.has(child.id)) {
          this.nodes.set(child.id, { node: child, parent: { id, index, siblings: page.children.length } })
        }
        const nested = candidates.get(child.id)
        if (nested && !this.open.has(child.id)) this.open.set(child.id, nested)
      })
      for (const edge of page.edges) this.edges.set(edge.id, edge)
    }
  }

  toggle(node: TopicNode, firstPage?: TopicChildPage) {
    const next = new Map(this.open)
    if (next.has(node.id)) next.delete(node.id)
    else next.set(node.id, { node, offset: 0, page: firstPage })
    return new TopicExpansion(next)
  }

  replace(branch: TopicBranch, change: Partial<Pick<TopicBranch, 'offset' | 'page' | 'error'>>) {
    if (this.open.get(branch.node.id) !== branch) return this
    return new TopicExpansion(new Map(this.open).set(branch.node.id, { ...branch, ...change }))
  }

  pinnedRoots(listed: readonly TopicNode[]) {
    const listedIds = new Set(listed.map(node => node.id))
    return [...this.open.values()].filter(({ node }) => node.node_type === 'topic' && !listedIds.has(node.id))
  }
}
