import { useId, useLayoutEffect, useRef } from 'react'
import Modal from '../components/Modal'
import type { ExampleNotebook, ExampleSource } from './data'
import '../components/reader.css'
import './example-source.css'

interface Props {
  notebook: ExampleNotebook
  source: ExampleSource
  passageIndex?: number
  onSelect: (selection: { sourceId: string; passageIndex?: number }) => void
  onClose: () => void
}

export function ExampleSourceViewer({ notebook, source, passageIndex, onSelect, onClose }: Props) {
  const titleId = useId()
  const back = useRef<HTMLButtonElement>(null)
  const passage = useRef<HTMLElement>(null)
  useLayoutEffect(() => {
    back.current?.focus({ preventScroll: true })
    passage.current?.scrollIntoView({ block: 'center' })
  }, [source, passageIndex])

  return <Modal fullscreen className="example-source reader-source" labelledBy={titleId} onClose={onClose}>
    <div className="reader-source-frame">
      <header className="reader-source-header">
        <button ref={back} className="reader-source-back" onClick={onClose}><span aria-hidden="true">← </span>Back</button>
        <div className="reader-source-heading">
          <h2 id={titleId}>{source.title}</h2>
          <p>{source.credit}</p>
        </div>
        <a className="reader-link sample-original" href={source.url} target="_blank" rel="noreferrer">Open original ↗</a>
      </header>

      <div key={source.id} className="reader-source-body">
        {source.passages.map((text, index) => (
          <section className="reader-source-quote" key={index}>
            <h3>Prepared summary {index + 1}{index === passageIndex && ' · Selected passage'}</h3>
            {index === passageIndex
              ? <mark ref={passage}>{text}</mark>
              : <div className="reader-source-text">{text}</div>}
          </section>
        ))}
        <section className="sample-related">
          <h3>Related sources</h3>
          {notebook.connections.filter(edge => edge.from === source.id || edge.to === source.id).map(edge => {
            const sourceId = edge.from === source.id ? edge.to : edge.from
            const related = notebook.sources.find(item => item.id === sourceId)
            return <button key={sourceId} onClick={() => onSelect({ sourceId })}>
              <span>{related?.title}<small>{edge.label}</small></span><span aria-hidden="true">→</span>
            </button>
          })}
        </section>
      </div>
    </div>
  </Modal>
}
