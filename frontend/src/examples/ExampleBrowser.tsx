import { useId, useLayoutEffect, useRef, useState } from 'react'
import Modal from '../components/Modal'
import RichText from '../components/LazyRichText'
import { answerCitations } from '../utils/citations'
import { exampleAnswer, examples, type ExampleNotebook, type ExampleSource } from './data'
import { ExampleMap } from './ExampleMap'
import transformers from './transformers.svg'
import psychology from './psychology.svg'
import astrophysics from './astrophysics.svg'
import './examples.css'

const covers: Record<string, string> = { transformers, psychology, astrophysics }

export type ExampleSelection = ExampleNotebook | 'gallery'

type GalleryProps = {
  onSelect: (notebook: ExampleNotebook) => void
  titleId?: string
}

export function ExampleGallery({ onSelect, titleId }: GalleryProps) {
  return <section className="example-gallery" aria-label="Example notebooks">
    <div className="example-gallery-heading">
      <h2 id={titleId} tabIndex={titleId ? -1 : undefined}>Explore examples</h2>
      <span>Interactive maps and cited answers · No API key needed</span>
    </div>
    <div className="example-cards">
      {examples.map(notebook => (
        <button key={notebook.id} className="example-card" aria-label={notebook.title} aria-haspopup="dialog"
          onClick={() => onSelect(notebook)}>
          <img src={covers[notebook.id]} alt="" width="280" height="112" />
          <span>
            <small>{notebook.subject}</small>
            <strong>{notebook.title}</strong>
          </span>
          <svg aria-hidden="true" width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.45">
            <path d="M3.5 12.5 12 4m-7 0h7v7" />
          </svg>
        </button>
      ))}
    </div>
  </section>
}

type BrowserProps = {
  selection: ExampleSelection
  onSelect: (selection: ExampleSelection) => void
  onClose: () => void
}

export function ExampleBrowser({ selection, onSelect, onClose }: BrowserProps) {
  const titleId = useId()
  useLayoutEffect(() => {
    document.getElementById(titleId)?.focus()
  }, [selection, titleId])

  return <Modal labelledBy={titleId} onClose={onClose} className="example-browser">
    <header className="example-bar reader-bar">
      {selection !== 'gallery' && <button className="reader-btn" onClick={() => onSelect('gallery')}>
        <span aria-hidden="true">←</span> All examples
      </button>}
      <button className="reader-btn reader-btn-secondary" onClick={onClose}>Back to workspace</button>
    </header>
    {selection === 'gallery'
      ? <ExampleGallery titleId={titleId} onSelect={onSelect} />
      : <Notebook key={selection.id} notebook={selection} titleId={titleId} />}
  </Modal>
}

type SourceSelection = { sourceId: string; passageIndex?: number }

function Notebook({ notebook, titleId }: { notebook: ExampleNotebook; titleId: string }) {
  const [question, setQuestion] = useState(notebook.questions[0])
  const [selection, setSelection] = useState<SourceSelection | null>(null)
  const [excluded, setExcluded] = useState<Set<string>>(new Set())
  const missing = notebook.sources.filter(item =>
    excluded.has(item.id) && question.evidence.some(ref => ref.sourceId === item.id))
  const mapStart = useRef<HTMLDivElement>(null)
  const answer = exampleAnswer(notebook, question)
  const { text, indices } = answerCitations(answer)
  const source = notebook.sources.find(item => item.id === selection?.sourceId)
  const openCitation = (index: number) => setSelection(question.evidence[index])

  function toggleSource(id: string) {
    const next = new Set(excluded)
    if (next.has(id)) next.delete(id)
    else next.add(id)
    setExcluded(next)
  }

  return <div className="example-layout">
    <aside className="example-overview">
      <img src={covers[notebook.id]} alt="" width="280" height="112" />
      <div>
        <small>Example · {notebook.subject}</small>
        <h2 id={titleId} tabIndex={-1}>{notebook.title}</h2>
        <p>{notebook.description}</p>
      </div>
      <section className="example-sources">
        <h3>Included sources · {notebook.sources.length - excluded.size} of {notebook.sources.length}</h3>
        {notebook.sources.map(item => (
          <div className="sample-source-row" key={item.id}>
            <label><input type="checkbox" checked={!excluded.has(item.id)}
              aria-label={`Include ${item.title}`} onChange={() => toggleSource(item.id)} /></label>
            <button aria-haspopup="dialog" onClick={() => setSelection({ sourceId: item.id })}>
              <span>{item.title}<small>{item.credit}</small></span>
              <span aria-hidden="true">↗</span>
            </button>
          </div>
        ))}
        <p>These examples use prepared answers and summaries of published research. No API key needed.</p>
      </section>
    </aside>
    <section className="example-conversation" aria-label="Explore the research">
      <div className="sample-map-title" ref={mapStart} tabIndex={-1}>
        <h3>Knowledge map</h3>
        <small>Choose a topic or open a source.</small>
      </div>
      <ExampleMap notebook={notebook} selected={question} excluded={excluded}
        onQuestion={setQuestion} onSource={sourceId => setSelection({ sourceId })} />
      <article aria-live="polite" aria-atomic="true">
        <small>Prepared answer · {question.topic}</small>
        <h3 className="reader-user">{question.question}</h3>
        {missing.length === 0
          ? <RichText className="reader-answer" text={text} citations={{ indices, open: openCitation }} />
          : <div className="sample-missing">
              <p>This answer needs {missing.map(source => source.kind).join(' and ')}.</p>
              <button className="reader-link" onClick={() => setExcluded(new Set(
                [...excluded].filter(id => !missing.some(source => source.id === id))
              ))}>Include missing sources</button>
            </div>}
      </article>
      <h3>More questions</h3>
      <ul className="reading-suggestions">
        {notebook.questions.filter(item => item !== question).map(item => (
          <li key={item.id}><button onClick={() => {
            setQuestion(item)
            mapStart.current?.focus({ preventScroll: true })
            mapStart.current?.scrollIntoView({ block: 'start' })
          }}>
            {item.question}<span aria-hidden="true">→</span>
          </button></li>
        ))}
      </ul>
    </section>
    {source && <ExampleSourceViewer notebook={notebook} source={source} passageIndex={selection?.passageIndex}
      onSelect={setSelection} onClose={() => setSelection(null)} />}
  </div>
}

type SourceProps = {
  notebook: ExampleNotebook
  source: ExampleSource
  passageIndex?: number
  onSelect: (selection: SourceSelection) => void
  onClose: () => void
}

function ExampleSourceViewer({ notebook, source, passageIndex, onSelect, onClose }: SourceProps) {
  const titleId = useId()
  const back = useRef<HTMLButtonElement>(null)
  const passage = useRef<HTMLElement>(null)
  useLayoutEffect(() => {
    back.current?.focus({ preventScroll: true })
    passage.current?.scrollIntoView({ block: 'center' })
  }, [source, passageIndex])
  return <Modal className="example-source reader-source" labelledBy={titleId} onClose={onClose}>
    <div className="reader-source-frame">
      <header className="reader-source-header">
        <button ref={back} className="reader-source-back" onClick={onClose}><span aria-hidden="true">← </span>Back</button>
        <div className="reader-source-heading">
          <h2 id={titleId}>{source.title}</h2>
          <p>{source.credit}</p>
        </div>
      </header>
      <div key={source.id} className="reader-source-body">
        <a className="sample-original" href={source.url} target="_blank" rel="noopener noreferrer">Read original paper ↗</a>
        {source.passages.map((text, index) => (
          <p key={index}>
            <small>Source summary {index + 1}{index === passageIndex && ' · Cited in answer'}</small>
            {index === passageIndex ? <mark ref={passage}>{text}</mark> : text}
          </p>
        ))}
        <section className="example-sources">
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
