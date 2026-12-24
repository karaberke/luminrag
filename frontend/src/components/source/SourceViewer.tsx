import { lazy, useCallback, useEffect, useId, useLayoutEffect, useMemo, useReducer, useRef, useState } from 'react'
import type { EvidenceChunk } from '../../types'
import { originalForEvidence, cachedSourceUrl, type RawFileRecord } from '../../storage/db'
import { evidenceQuoteChoices, evidenceWithContext, presentationFigures, sourceDisplayName, sourceLocation, sourceUrl, validatedEvidenceQuote } from '../../utils/source'
import { errorMessage } from '../../utils/api'
import RichText from '../LazyRichText'
import LazyView from '../LazyView'
import '../reader.css'

const PdfSourceView = lazy(() => import('./PdfSourceView'))
const WordSourceView = lazy(() => import('./WordSourceView'))

function PdfPassage({ text, quote }: { text: string; quote: string | null }) {
  const [expanded, setExpanded] = useState(false)
  return <details className="reader-source-passage" onToggle={event => setExpanded(event.currentTarget.open)}>
    <summary>{quote ? 'Supporting quote' : 'Saved passage'}</summary>
    {quote && <blockquote>{quote}</blockquote>}
    {expanded && quote?.trim() !== text.trim() && <RichText text={text} className="reader-source-text" />}
  </details>
}

export default function SourceViewer({ chunk: originalChunk, onClose }: { chunk: EvidenceChunk; onClose: () => void }) {
  const choices = useMemo(() => evidenceQuoteChoices(evidenceWithContext(originalChunk)), [originalChunk])
  const [selected, setSelected] = useState<EvidenceChunk>()
  const excerpt = selected ? Math.max(0, choices.indexOf(selected)) : 0
  const chunk = choices[excerpt]
  const [, refreshFigures] = useReducer((version: number) => version + 1, 0)
  useEffect(() => {
    if (chunk.modality !== 'office' || !chunk.slide_number) return
    window.addEventListener('lumin-assets-updated', refreshFigures)
    return () => window.removeEventListener('lumin-assets-updated', refreshFigures)
  }, [chunk.modality, chunk.slide_number])
  const titleId = useId()
  const dialog = useRef<HTMLDialogElement>(null)
  const back = useRef<HTMLButtonElement>(null)
  const isNote = chunk.modality === 'note'
  // A record read for another source must never be shown (or previewed) for this one.
  const sourceKey = `${chunk.source}\u0000${chunk.source_filename ?? ''}`
  const [opened, setOpened] = useState<{ key: string; record: RawFileRecord | null; error: string | null }>()
  const current = opened?.key === sourceKey ? opened : undefined
  const original = current?.record
  const filename = sourceDisplayName(chunk)
  const extension = original?.name.split('.').at(-1)?.toLowerCase()
  // Keep long extractions out of the way even while IndexedDB is opening the PDF.
  const showPdf = !isNote && (original === undefined ? chunk.modality === 'pdf' || /\.pdf$/i.test(filename) : extension === 'pdf')
  const quote = validatedEvidenceQuote(chunk)
  // Any change to the citation remounts the PDF view and discards a page it resolved for the previous one.
  const citationKey = `${JSON.stringify([sourceKey, chunk.id, chunk.page, chunk.page_end, quote, chunk.text])}`
  const [resolvedCited, setResolvedCited] = useState<{ key: string; page: number }>()
  const citedPage = resolvedCited?.key === citationKey ? resolvedCited.page : chunk.page
  const location = sourceLocation(resolvedCited?.key === citationKey ? { ...chunk, page: citedPage, page_end: null } : chunk)
  const resolveCitedPage = useCallback((page: number) => setResolvedCited({ key: citationKey, page }), [citationKey])
  const originalId = original && (cachedSourceUrl(chunk.source) ? chunk.source : original.name)
  const originalHref = originalId && cachedSourceUrl(originalId) && sourceUrl(originalId, chunk.modality, citedPage, chunk.timestamp)

  useLayoutEffect(() => {
    const element = dialog.current
    if (!element) return
    const trigger = document.activeElement
    element.showModal()
    back.current?.focus({ preventScroll: true })
    return () => {
      element.close()
      if (trigger instanceof HTMLElement && trigger.isConnected) trigger.focus({ preventScroll: true })
    }
  }, [])

  useEffect(() => {
    if (isNote) return
    let cancelled = false
    originalForEvidence(chunk.source, chunk.source_filename)
      .then((record) => { if (!cancelled) setOpened({ key: sourceKey, record: record ?? null, error: null }) })
      .catch((cause) => { if (!cancelled) setOpened({ key: sourceKey, record: null, error: errorMessage(cause) }) })
    return () => { cancelled = true }
  }, [chunk.source, chunk.source_filename, sourceKey, isNote])

  function renderOriginal() {
    const figures = presentationFigures(chunk)
    if (figures.length) return <div className="reader-slide-figures">
      {figures.map((url, index) => <img key={url} src={url} loading="lazy" decoding="async"
        alt={`Figure from slide ${chunk.slide_number} of ${filename}${figures.length > 1 ? ` (${index + 1} of ${figures.length})` : ''}`} />)}
    </div>
    if (original === undefined) return <p role="status" className="reader-source-status">Opening the original saved on this device…</p>
    if (original === null) return current?.error
      ? <p role="alert" className="reader-source-error">{current.error}</p>
      : <p role="status" className="reader-source-status">The original file is not saved on this device. Import a backup or upload the file to open it here.</p>

    if (extension === 'pdf' || extension === 'docx') {
      return <LazyView key={citationKey}
        loading={<p role="status" className="reader-source-status">Loading {extension === 'pdf' ? 'PDF viewer' : 'Word preview'}…</p>}
        fallback={<p role="alert" className="reader-source-error">Preview unavailable. Open the original to see the document.</p>}>
        {extension === 'pdf'
          ? <PdfSourceView original={original.blob} chunk={chunk} quote={quote} onResolvedCitedPage={resolveCitedPage} />
          : <WordSourceView original={original.blob} quote={quote} passage={chunk.text} />}
      </LazyView>
    }
    if (originalHref && chunk.modality === 'video') {
      return <video className="reader-source-media" aria-label={`Original video from ${filename}`} playsInline controls preload="metadata" src={originalHref} />
    }
    if (originalHref && chunk.modality === 'audio') {
      return <audio className="reader-source-media" aria-label={`Original audio from ${filename}`} controls preload="metadata" src={originalHref} />
    }
    return <p role="status" className="reader-source-status">Open the original to see its formatting.</p>
  }

  const passageTitle = isNote ? 'Your note' : quote ? 'Supporting quote' : 'Saved passage'
  const fullPassage = <RichText text={chunk.text} className="reader-source-text" />
  const quotePicker = choices.length > 1 && <select aria-label="Supporting quote" value={excerpt}
    onChange={event => setSelected(choices[Number(event.target.value)])}>
    {choices.map((_, index) => <option key={index} value={index}>Quote {index + 1} of {choices.length}</option>)}
  </select>

  return (
    <dialog
      ref={dialog}
      aria-modal="true"
      aria-labelledby={titleId}
      className="reader-source"
      onCancel={(event) => { event.preventDefault(); onClose() }}
    >
      <div className="reader-source-frame">
        <header className="reader-source-header">
          <button ref={back} type="button" className="reader-source-back" title="Close source viewer" onClick={onClose}><span aria-hidden="true">← </span>Back</button>
          <div className="reader-source-heading">
            <h2 id={titleId}>{filename}</h2>
            {location && <p>{location}</p>}
          </div>
          {originalHref && (
            <a className="reader-link" href={originalHref} target="_blank" rel="noreferrer">
              Open original ↗
            </a>
          )}
        </header>

        {showPdf && <section aria-label={passageTitle} className="reader-source-quote reader-pdf-passage">
          {quotePicker}
          <PdfPassage key={citationKey} text={chunk.text} quote={quote} />
        </section>}
        <div className="reader-source-body">
          {!showPdf && <section aria-label={passageTitle} className="reader-source-quote">
            <h3>{passageTitle}</h3>
            {quotePicker}
            {quote ? <>
              <blockquote>{quote}</blockquote>
              {quote.trim() !== chunk.text.trim() && (
                <details className="reader-source-passage">
                  <summary>Full passage</summary>
                  {fullPassage}
                </details>
              )}
            </> : fullPassage}
          </section>}

          {!isNote && <section aria-label="Original document" className="reader-source-original">
            {renderOriginal()}
          </section>}
        </div>
      </div>
    </dialog>
  )
}
