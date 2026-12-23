import { useEffect, useMemo, useRef, useState } from 'react'
import GraphExplorer from '../components/GraphExplorer'
import '../components/graph/graphPanel.css'
import type { GraphNode } from '../types'
import type { GraphTab } from '../utils/graph'
import type { ExampleNotebook, ExampleQuestion } from './data'
import { answerNodes, exampleGraph } from './exampleGraph'

interface Props {
  notebook: ExampleNotebook
  selected: ExampleQuestion
  onQuestion: (question: ExampleQuestion) => void
  onSource: (id: string, passageIndex?: number) => void
  onClose: () => void
  answerOnly: boolean
}

function detailsLabel(node: GraphNode) {
  if (node.node_type === 'topic') return 'View answer'
  return node.node_type === 'subtopic' ? 'View source' : 'View passage'
}

export function ExampleMap({ notebook, selected, onQuestion, onSource, onClose, answerOnly }: Props) {
  const [scope, setScope] = useState<GraphTab>(answerOnly ? 'subgraph' : 'full')
  const graph = useMemo(() => exampleGraph(notebook), [notebook])
  const back = useRef<HTMLButtonElement>(null)
  useEffect(() => { back.current?.focus({ preventScroll: true }) }, [])

  function openDetails(node: GraphNode) {
    const question = notebook.questions.find(item => item.id === node.id)
    if (question) {
      onQuestion(question)
      onClose()
    } else {
      onSource(node.source_ids[0], graph.passages.get(node.id))
    }
  }

  return <>
    <header className="graph-header">
      <button type="button" ref={back} className="graph-button" onClick={onClose} aria-label="Back to conversation">‹ Back</button>
      <h2>Knowledge graph</h2>
    </header>
    <GraphExplorer source={graph.source} revision={0} readingSize={100} scope={scope} onScopeChange={setScope}
      answerIds={answerNodes(selected)} onViewDetails={openDetails} detailsLabel={detailsLabel} />
  </>
}
