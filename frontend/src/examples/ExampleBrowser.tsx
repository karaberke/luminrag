import { lazy, Suspense, useId, useLayoutEffect, useRef, useState } from 'react'
import Modal from '../components/Modal'
import MessageBubble from '../components/MessageBubble'
import { GraphButton, ReaderBrand } from '../components/ReaderControls'
import { exampleAnswer, examples, type ExampleNotebook, type ExampleQuestion } from './data'
import { ExampleSourceViewer } from './ExampleSourceViewer'
import transformers from './transformers.svg'
import psychology from './psychology.svg'
import astrophysics from './astrophysics.svg'
import './examples.css'

const ExampleMap = lazy(() => import('./ExampleMap').then(module => ({ default: module.ExampleMap })))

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

  return <Modal fullscreen labelledBy={titleId} onClose={onClose} className="example-browser">
    {selection === 'gallery' ? <>
      <header className="reader-header">
        <div className="reader-bar">
          <div className="reader-start"><ReaderBrand /></div>
          <button className="reader-btn reader-btn-secondary" onClick={onClose}>Back to workspace</button>
        </div>
      </header>
      <ExampleGallery titleId={titleId} onSelect={onSelect} />
    </> : <Notebook key={selection.id} notebook={selection} titleId={titleId}
      onGallery={() => onSelect('gallery')} onClose={onClose} />}
  </Modal>
}

type SourceSelection = { sourceId: string; passageIndex?: number }

interface NotebookProps {
  notebook: ExampleNotebook
  titleId: string
  onGallery: () => void
  onClose: () => void
}

function Notebook({ notebook, titleId, onGallery, onClose }: NotebookProps) {
  const [question, setQuestion] = useState(notebook.questions[0])
  const [selection, setSelection] = useState<SourceSelection | null>(null)
  const [showSources, setShowSources] = useState(false)
  const [graph, setGraph] = useState<'all' | 'answer' | null>(null)
  const [excluded, setExcluded] = useState<Set<string>>(new Set())
  const [filter, setFilter] = useState('')
  const feed = useRef<HTMLDivElement>(null)
  const suggestions = useRef<HTMLElement>(null)
  const sourceTitle = useId()
  const graphTitle = useId()
  const source = notebook.sources.find(item => item.id === selection?.sourceId)
  const missing = notebook.sources.filter(item =>
    excluded.has(item.id) && question.evidence.some(ref => ref.sourceId === item.id))
  const term = filter.trim().toLowerCase()
  const choices = notebook.questions.filter(q => term
    ? [q.question, q.topic].some(text => text.toLowerCase().includes(term))
    : q !== question)

  useLayoutEffect(() => {
    if (term) suggestions.current?.scrollIntoView({ block: 'nearest' })
  }, [term])

  function selectQuestion(next: ExampleQuestion) {
    setQuestion(next)
    setFilter('')
    feed.current?.focus({ preventScroll: true })
    if (feed.current) feed.current.scrollTop = 0
  }

  function toggleSource(id: string) {
    const next = new Set(excluded)
    if (next.has(id)) next.delete(id)
    else next.add(id)
    setExcluded(next)
  }

  const answer = exampleAnswer(notebook, question)
  return <>
    <header className="reader-header">
      <div className="reader-bar">
        <div className="reader-start">
          <ReaderBrand />
          <button className="reader-ws-trigger" aria-label={`Choose example, currently ${notebook.title}`} onClick={onGallery}>
            <span className="reader-ws-name" id={titleId} tabIndex={-1}>{notebook.title}</span>
            <svg className="reader-chevron" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.5" aria-hidden="true"><path d="M4.5 6.25L8 9.75l3.5-3.5" /></svg>
          </button>
        </div>
        <div className="reader-end">
          <button className="reader-btn reader-btn-primary" aria-haspopup="dialog" onClick={() => setShowSources(true)}>Sources</button>
          <GraphButton open={!!graph} onClick={() => setGraph('all')} />
          <button className="reader-btn reader-btn-icon" aria-label="Back to workspace" title="Back to workspace" onClick={onClose}>
            <svg width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.5" aria-hidden="true"><path d="m3 3 10 10M13 3 3 13" /></svg>
          </button>
        </div>
      </div>
    </header>
    <div className="workspace-notice">Example · Prepared answers and source summaries</div>
    <div className={`reading-layout${source ? ' reading-layout--source' : ''}`}>
      <main className="reading-main" aria-label="Example conversation">
        <div className="reading-feed" ref={feed} tabIndex={-1}>
          <div className="reading-thread">
            <div className="reading-exchange">
              <div key={question.id} aria-live="polite">
                <MessageBubble message={{ role: 'user', content: question.question }} />
                <div className="reading-turn reading-turn--assistant">
                  {missing.length === 0
                    ? <MessageBubble message={{ role: 'assistant', ...answer }}
                        onViewGraph={() => setGraph('answer')}
                        exampleSource={index => {
                          const ref = question.evidence[index]
                          const paper = notebook.sources.find(item => item.id === ref.sourceId)!
                          return { url: paper.url, open: () => setSelection(ref) }
                        }} />
                    : <div className="sample-missing">
                        <p>This answer needs {missing.map(item => item.kind).join(' and ')}.</p>
                        <button className="reader-link" onClick={() => setExcluded(new Set(
                          [...excluded].filter(id => !missing.some(item => item.id === id))
                        ))}>Include missing sources</button>
                      </div>}
                </div>
              </div>
              <section ref={suggestions} className="example-questions" aria-label="Prepared questions">
                <h3>{term ? 'Matching questions' : 'More questions'}</h3>
                {choices.length ? <ul className="reading-suggestions">
                  {choices.map(q => <li key={q.id}><button onClick={() => selectQuestion(q)}>
                    {q.question}<span aria-hidden="true">→</span>
                  </button></li>)}
                </ul> : <p role="status">No matching questions. Try another word or clear the search.</p>}
              </section>
            </div>
          </div>
        </div>
        <div className="reading-composer">
          <div className="reading-composer-inner">
            <form className="reader-composer" role="search" onSubmit={event => {
              event.preventDefault()
              if (term && choices.length) selectQuestion(choices[0])
            }}>
              <div className="reader-composer-box">
                <input className="reader-textarea" type="search" value={filter} aria-label="Find a prepared question"
                  placeholder="Find a prepared question…" onChange={event => setFilter(event.target.value)} />
                <div className="reader-toolbar">
                  <div className="reader-controls">
                    <button type="button" className="reader-options-trigger" onClick={onGallery}>All examples</button>
                    <small>{notebook.sources.length - excluded.size} of {notebook.sources.length} sources</small>
                  </div>
                  <button aria-label="Open first matching question" className="reader-send" disabled={!term || !choices.length}>
                    <svg width="18" height="18" viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.6" aria-hidden="true"><path d="M10 16V4m-5 5 5-5 5 5" /></svg>
                  </button>
                </div>
              </div>
            </form>
          </div>
        </div>
      </main>
    </div>
    {showSources && <Modal labelledBy={sourceTitle} className="example-sources" onClose={() => setShowSources(false)}>
      <header className="dialog-header">
        <h2 id={sourceTitle}>Sources</h2>
        <button onClick={() => setShowSources(false)}>Done</button>
      </header>
      <p>{notebook.description}</p>
      {notebook.sources.map(item => (
        <div className="sample-source-row" key={item.id}>
          <label><input type="checkbox" checked={!excluded.has(item.id)}
            aria-label={`Include ${item.title}`} onChange={() => toggleSource(item.id)} /></label>
          <button aria-haspopup="dialog" onClick={() => setSelection({ sourceId: item.id })}>
            <span>{item.title}<small>{item.credit}</small></span><span aria-hidden="true">↗</span>
          </button>
        </div>
      ))}
      <p>Uncheck a source to see which answers depend on it.</p>
    </Modal>}
    {graph && <Modal fullscreen className="example-graph" labelledBy={graphTitle} onClose={() => setGraph(null)}>
      <aside className="graph-inspector graph-inspector--full" aria-label="Knowledge graph">
        <span id={graphTitle} className="sr-only">Knowledge graph</span>
        <Suspense fallback={<p role="status" className="reading-status">Opening graph…</p>}>
          <ExampleMap notebook={notebook} selected={question} answerOnly={graph === 'answer'}
            onQuestion={selectQuestion} onSource={(sourceId, passageIndex) => setSelection({ sourceId, passageIndex })}
            onClose={() => setGraph(null)} />
        </Suspense>
      </aside>
    </Modal>}
    {source && <ExampleSourceViewer notebook={notebook} source={source} passageIndex={selection?.passageIndex}
      onSelect={setSelection} onClose={() => setSelection(null)} />}
  </>
}
