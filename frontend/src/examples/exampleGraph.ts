import { PAGE_SIZE, type ExplorerPage, type ExplorerSource, type ExplorerView } from '../components/graph/useExplorerPage'
import type { GraphEdge, GraphNode } from '../types'
import type { ExampleNotebook, ExampleQuestion } from './data'

// Short labels keep the map readable. The full summaries live in the notebook.
const passageLabels: Record<string, string[]> = {
  attention: ['Attention weights', 'Decoder masking', 'Position signals'],
  bert: ['Bidirectional context', 'Masking probabilities', 'The [CLS] token'],
  vit: ['Patch embeddings', 'Image classification'],
  prose: ['Recall experiment', 'Delayed recall'],
  words: ['Vocabulary practice', 'Repeated retrieval'],
  spacing: ['Study schedule', 'Optimal review gap'],
  'black-holes': ['Rising frequency', 'Mass lost as waves'],
  'neutron-stars': ['Neutron star masses', 'Distance and gamma rays'],
  light: ['Gamma-ray delay', 'Afterglow timeline'],
}

const passageId = (id: string, index: number) => `${id}/${index}`

export function answerNodes(question: ExampleQuestion) {
  const ids = new Set([question.id])
  for (const { sourceId, passageIndex } of question.evidence) {
    ids.add(sourceId)
    ids.add(passageId(sourceId, passageIndex))
  }
  return [...ids]
}

export function exampleGraph(notebook: ExampleNotebook) {
  const roots: GraphNode[] = notebook.questions.map(question => ({
    id: question.id, name: question.topic, node_type: 'topic', summary: question.question,
    source_ids: [...new Set(question.evidence.map(ref => ref.sourceId))],
  }))
  const nodes = [...roots]
  const edges: GraphEdge[] = []
  const passages = new Map<string, number>()
  const links: [number, number][] = []
  const children: Record<string, number> = {}
  function connect(source: string, target: string, relation: string) {
    edges.push({ id: `${source}>${target}`, source, target, relation })
    if (relation !== 'RELATED_TO') children[source] = (children[source] ?? 0) + 1
  }

  // Topics are related when their answers cite the same paper.
  roots.forEach((root, index) => {
    for (const id of root.source_ids) connect(root.id, id, 'HAS_SUBTOPIC')
    for (let i = 0; i < index; i++) {
      if (!root.source_ids.some(id => roots[i].source_ids.includes(id))) continue
      links.push([i, index])
      connect(roots[i].id, root.id, 'RELATED_TO')
    }
  })
  for (const source of notebook.sources) {
    nodes.push({ id: source.id, name: source.kind, node_type: 'subtopic', source_ids: [source.id],
      summary: `${source.title} · ${source.credit}` })
    source.passages.forEach((summary, index) => {
      const id = passageId(source.id, index)
      const name = passageLabels[source.id]?.[index] ?? `${source.kind} · Passage ${index + 1}`
      nodes.push({ id, name, node_type: 'content', source_ids: [source.id], summary })
      passages.set(id, index)
      connect(source.id, id, 'HAS_CONTENT')
    })
  }
  for (const { from, to } of notebook.connections) connect(from, to, 'RELATED_TO')

  function results(view: ExplorerView): GraphNode[] {
    switch (view.view) {
      case 'topics': return roots
      case 'answer': return nodes.filter(node => view.hops.includes(node.id))
      case 'search': {
        const query = view.query.toLowerCase()
        return nodes.filter(node => [node.name, node.summary].some(text => text?.toLowerCase().includes(query)))
      }
      case 'topic':
        return nodes.filter(node => edges.some(edge => edge.source === view.node_id &&
          edge.target === node.id && edge.relation !== 'RELATED_TO'))
      case 'concept':
        return nodes.filter(node => edges.some(edge =>
          (edge.source === view.node_id && edge.target === node.id) ||
          (edge.target === view.node_id && edge.source === node.id)))
    }
  }

  function page(view: ExplorerView, offset: number): ExplorerPage {
    const matches = results(view)
    const visible = matches.slice(offset, offset + PAGE_SIZE)
    // Focused pages include the parent before the paginated results.
    const focus = 'node_id' in view && nodes.find(node => node.id === view.node_id)
    if (focus) visible.unshift(focus)
    const ids = new Set(visible.map(node => node.id))
    const shown = edges.filter(edge => ids.has(edge.source) && ids.has(edge.target) &&
      (view.view !== 'topic' || edge.source === view.node_id))
    return { nodes: visible, edges: shown, edge_total: shown.length, child_counts: children,
      total: matches.length, offset, has_more: offset + PAGE_SIZE < matches.length }
  }

  const source: ExplorerSource = {
    id: `example:${notebook.id}`,
    topics: async () => ({ nodes: roots, edges: links }),
    page: async (view, offset) => page(view, offset),
  }
  return { source, passages }
}
