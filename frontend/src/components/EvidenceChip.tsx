import { useId, useState } from 'react'
import type { EvidenceChunk } from '../types'
import RichText from './LazyRichText'
import { chunkSourceUrl, evidenceWithContext, openSourceEvidence, sourceDisplayName, sourceLocation } from '../utils/source'

const provenance = {
  dense: { label: 'Dense', title: 'Found via vector search' },
  graph: { label: 'Graph', title: 'Found via the knowledge graph' },
  both: { label: 'Both', title: 'Found by vector search and the knowledge graph' },
}

export type ExampleSourceAction = { url: string; open: () => void }

interface Props {
  chunk: EvidenceChunk
  index: number
  cited?: boolean
  expanded?: boolean
  onExpandedChange?: (expanded: boolean) => void
  exampleSource?: ExampleSourceAction
}

export default function EvidenceChip({ chunk: original, index, cited = false, expanded, onExpandedChange, exampleSource }: Props) {
  const chunk = exampleSource ? original : evidenceWithContext(original)
  const [localExpanded, setLocalExpanded] = useState(false)
  const isExpanded = expanded ?? localExpanded
  const passageId = useId()
  const filename = exampleSource ? chunk.title || chunk.source : sourceDisplayName(chunk)
  const location = sourceLocation(chunk)
  const route = chunk.retrieval_source && provenance[chunk.retrieval_source]

  function togglePassage() {
    setLocalExpanded(!isExpanded)
    onExpandedChange?.(!isExpanded)
  }

  return (
    <article aria-label={`Source ${index + 1}: ${filename}`} className="evidence-row">
      <div className="evidence-row-heading">
        <span aria-hidden="true" className="evidence-index">[{index + 1}]</span>
        <strong>{filename}</strong>
        {cited && <span className="evidence-cited">Cited</span>}
      </div>
      <div className="evidence-meta">
        {location && <span>{location}</span>}
        {route && <span title={route.title}>{route.label}</span>}
      </div>
      <div id={passageId} role={isExpanded ? 'region' : undefined} aria-label={isExpanded ? `Passage from ${filename}` : undefined}>
        <RichText text={chunk.text} className={isExpanded ? 'evidence-text' : 'evidence-text line-clamp-3'} />
      </div>
      <div className="evidence-row-actions">
        <button type="button" aria-expanded={isExpanded} aria-controls={passageId} onClick={togglePassage}>{isExpanded ? 'Collapse passage' : 'Show full passage'}</button>
        <button type="button" aria-haspopup="dialog" onClick={event => {
          event.currentTarget.focus({ preventScroll: true })
          if (exampleSource) exampleSource.open()
          else openSourceEvidence(chunk)
        }}>View in source</button>
        {chunk.modality !== 'note' && (
          <a href={exampleSource ? exampleSource.url : chunkSourceUrl(chunk)} target="_blank" rel="noreferrer" aria-label={`Open original ${filename}`}>
            Open original <span aria-hidden="true">↗</span>
          </a>
        )}
      </div>
    </article>
  )
}
