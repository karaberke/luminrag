import { useId, useState } from 'react'
import type { Message, RoutingMode } from '../types'
import EvidenceChip, { type ExampleSourceAction } from './EvidenceChip'
import ReflectionBadge from './ReflectionBadge'
import RichText from './LazyRichText'
import { answerCitations } from '../utils/citations'
import { openSourceEvidence } from '../utils/source'
import './reader.css'

const modeLabel: Record<RoutingMode, string> = {
  dense: 'Dense RAG',
  graph: 'Graph RAG',
  hybrid: 'Hybrid RAG',
  none: 'No retrieval',
}

interface Props {
  message: Omit<Message, 'timestamp' | 'id'>
  onViewGraph?: () => void
  exampleSource?: (index: number) => ExampleSourceAction
}

function documentCoverage({ evidence = [], context_passage_count: count, coverage_document_count: total }: Props['message']) {
  if (total == null || count == null || count > evidence.length) return null
  const reached = new Set(evidence.slice(0, count).map(chunk => chunk.source)).size
  if (reached > total) return null
  if (!total) return 'No eligible documents.'
  const label = `The model received text from ${reached} of ${total} document${total === 1 ? '' : 's'}.`
  return reached < total ? label + ' Ask about a missing document by name.' : label
}

export default function MessageBubble({ message, onViewGraph, exampleSource }: Props) {
  const [showEvidence, setShowEvidence] = useState(false)
  const [expandedChips, setExpandedChips] = useState<Set<number>>(() => new Set())
  const evidenceId = useId()
  if (message.role === 'user') return <h2 className="reader-user">{message.content}</h2>

  const { text, indices: cited } = answerCitations(message)
  const evidence = message.evidence ?? []
  const coverage = !exampleSource && documentCoverage(message)
  const passages = evidence.length === 1 ? 'passage' : 'passages'
  const sourceLabel = exampleSource
    ? `${evidence.length} prepared ${passages} · ${cited.size} cited`
    : `Sources · ${cited.size} ${cited.size === 1 ? 'citation' : 'citations'}`
  const hops = message.hops?.length ?? 0
  const openCitation = (index: number) => {
    if (exampleSource) exampleSource(index).open()
    else openSourceEvidence(evidence[index])
  }

  const setChipExpanded = (index: number, expanded: boolean) =>
    setExpandedChips((previous) => {
      const next = new Set(previous)
      if (expanded) next.add(index)
      else next.delete(index)
      return next
    })

  return (
    <article className="reader-turn">
      <div className="reader-answer">
        <RichText text={text} citations={{ indices: cited, open: openCitation }} />
      </div>

      <div className="answer-tools">
        {coverage && <p className="answer-coverage">{coverage}</p>}
        {evidence.length > 0 && (
          <button type="button" className="answer-evidence-toggle" aria-expanded={showEvidence}
            aria-controls={evidenceId} onClick={() => setShowEvidence(value => !value)}>
            <span aria-hidden="true">{showEvidence ? '▾' : '▸'}</span>
            {sourceLabel}
          </button>
        )}
        {onViewGraph && (
          <button type="button" className="reader-link" onClick={event => {
            event.currentTarget.focus({ preventScroll: true })
            onViewGraph()
          }}>View answer graph</button>
        )}
        {message.reflection && <ReflectionBadge verdict={message.reflection} />}
        {message.routing_mode && (
          <details className="reader-retrieval">
            <summary>Retrieval</summary>
            <p>{modeLabel[message.routing_mode]}{hops > 0 && ` · ${hops} graph node${hops === 1 ? '' : 's'}`}</p>
          </details>
        )}
      </div>

      {evidence.length > 0 && (
        <div id={evidenceId} className="reader-evidence" hidden={!showEvidence}>
          {showEvidence && !exampleSource && <p>
            {evidence.length} {passages} found
            {message.context_passage_count != null && ` · ${message.context_passage_count} sent to the model`}
          </p>}
          {showEvidence && evidence.map((chunk, index) => (
            <EvidenceChip key={chunk.id} chunk={chunk} index={index} cited={cited.has(index)} exampleSource={exampleSource?.(index)}
              expanded={expandedChips.has(index)} onExpandedChange={expanded => setChipExpanded(index, expanded)} />
          ))}
        </div>
      )}
    </article>
  )
}
