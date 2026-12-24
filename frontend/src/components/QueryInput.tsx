import {
  useLayoutEffect,
  useEffect,
  useId,
  useRef,
  useState,
  type ChangeEvent,
  type KeyboardEvent as ReactKeyboardEvent,
} from 'react'
import type { QueryRoutingMode } from '../types'
import type { PdfRanking, QuerySettings } from '../utils/query'
import './controls.css'

export type RoutingMode = QueryRoutingMode

interface Props {
  onSubmit: (query: string) => void
  options: QuerySettings
  onOptionsChange: (options: QuerySettings) => void
  loading: boolean
}

const ROUTING_LABELS: Record<RoutingMode, string> = {
  auto: 'Automatic',
  dense: 'Text',
  graph: 'Graph',
  hybrid: 'Text + graph',
}

const PDF_RANKING: Record<PdfRanking, { label: string; description: string }> = {
  auto: { label: 'Automatic', description: 'By default, LuminRAG picks the best matches for your question.' },
  all: { label: 'All documents', description: 'LuminRAG will try to include a passage from each document.' },
  relevance: { label: 'Relevance', description: 'Use the closest matches, even when they come from one document.' },
  balanced: { label: 'Balanced', description: 'Favor different documents when passages are equally relevant.' },
}

const ANSWER_MODES = [
  { value: 'fast', label: 'Fast' },
  { value: 'thorough', label: 'Thorough' },
] as const

export default function QueryInput({
  onSubmit,
  options,
  onOptionsChange,
  loading,
}: Props) {
  const [value, setValue] = useState('')
  const [showOptions, setShowOptions] = useState(false)
  const textareaRef = useRef<HTMLTextAreaElement>(null)
  const optionsRef = useRef<HTMLDivElement>(null)
  const optionsTriggerRef = useRef<HTMLButtonElement>(null)
  const panelRef = useRef<HTMLDivElement>(null)
  const baseId = useId()
  const optionsPanelId = baseId + '-options'
  const sourceHintId = baseId + '-source-hint'
  const routingId = baseId + '-routing'
  const pdfRankingId = baseId + '-pdf-ranking'
  const relevancyId = baseId + '-relevancy'
  const maxSourcesId = baseId + '-max-sources'
  const { routingMode, queryMode, pdfRanking = 'auto', maxSources } = options
  const relevancyPercent = Math.round((options.minRelevancy ?? 0) * 100)
  const relevancyLabel = relevancyPercent === 0 ? 'Off' : relevancyPercent + '%'

  useLayoutEffect(() => {
    const field = textareaRef.current
    if (!field) return
    field.style.height = 'auto'
    field.style.height = Math.min(field.scrollHeight, 160) + 'px'
  }, [value])

  useLayoutEffect(() => {
    const panel = panelRef.current
    const anchor = optionsTriggerRef.current
    const form = anchor?.form
    if (!showOptions || !panel || !anchor || !form) return
    const container = anchor.closest('.reading-feed, main')
    const viewport = window.visualViewport
    const place = () => {
      const bounds = container?.getBoundingClientRect()
      const top = Math.max(bounds?.top ?? 0, viewport?.offsetTop ?? 0)
      const bottom = Math.min(bounds?.bottom ?? window.innerHeight, (viewport?.offsetTop ?? 0) + (viewport?.height ?? window.innerHeight))
      const button = anchor.getBoundingClientRect()
      const composer = form.getBoundingClientRect()
      const above = button.top - top - 12
      const below = bottom - composer.bottom - 12
      const openAbove = below < panel.scrollHeight + 2 && above >= below
      panel.style.top = openAbove ? 'auto' : 'calc(100% + 6px)'
      panel.style.bottom = openAbove ? composer.bottom - button.top + 6 + 'px' : 'auto'
      panel.style.maxHeight = Math.max(0, openAbove ? above : below) + 'px'
    }
    place()
    const observer = typeof ResizeObserver === 'undefined' ? null : new ResizeObserver(place)
    observer?.observe(form)
    for (const child of panel.children) observer?.observe(child)
    container?.addEventListener('scroll', place)
    window.addEventListener('resize', place)
    viewport?.addEventListener('resize', place)
    return () => {
      observer?.disconnect()
      container?.removeEventListener('scroll', place)
      window.removeEventListener('resize', place)
      viewport?.removeEventListener('resize', place)
    }
  }, [showOptions])

  useEffect(() => {
    if (!showOptions) return
    const closeOutside = (event: Event) => {
      if (!optionsRef.current?.contains(event.target as Node)) setShowOptions(false)
    }
    const onEscape = (event: KeyboardEvent) => {
      if (event.key !== 'Escape' || event.isComposing) return
      event.preventDefault()
      event.stopPropagation()
      setShowOptions(false)
      optionsTriggerRef.current?.focus()
    }
    document.addEventListener('pointerdown', closeOutside)
    document.addEventListener('focusin', closeOutside)
    document.addEventListener('keydown', onEscape)
    return () => {
      document.removeEventListener('pointerdown', closeOutside)
      document.removeEventListener('focusin', closeOutside)
      document.removeEventListener('keydown', onEscape)
    }
  }, [showOptions])

  const submit = () => {
    const trimmed = value.trim()
    if (!trimmed || loading) return
    onSubmit(trimmed)
    setValue('')
    textareaRef.current?.focus()
  }
  const handleTextareaKeyDown = (event: ReactKeyboardEvent<HTMLTextAreaElement>) => {
    if (event.nativeEvent.isComposing || event.nativeEvent.keyCode === 229) return
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault()
      submit()
    }
  }
  const handleMaxSourcesChange = (event: ChangeEvent<HTMLInputElement>) => {
    const { value, valueAsNumber } = event.currentTarget
    if (value === '') onOptionsChange({ ...options, maxSources: undefined })
    else if (Number.isFinite(valueAsNumber)) {
      onOptionsChange({ ...options, maxSources: Math.max(1, Math.min(50, Math.floor(valueAsNumber))) })
    }
  }
  const activeChips = []
  if (pdfRanking !== 'auto') activeChips.push({
    label: PDF_RANKING[pdfRanking].label,
    remove: () => onOptionsChange({ ...options, pdfRanking: 'auto' }),
  })
  if (routingMode !== 'auto') activeChips.push({
    label: ROUTING_LABELS[routingMode] + ' search',
    remove: () => onOptionsChange({ ...options, routingMode: 'auto' }),
  })
  if (relevancyPercent > 0) activeChips.push({
    label: 'Minimum relevance ' + relevancyPercent + '%',
    remove: () => onOptionsChange({ ...options, minRelevancy: undefined }),
  })
  if (maxSources !== undefined) activeChips.push({
    label: 'Max ' + maxSources + (maxSources === 1 ? ' passage' : ' passages'),
    remove: () => onOptionsChange({ ...options, maxSources: undefined }),
  })

  return (
    <form
      className="reader-composer"
      onSubmit={(event) => { event.preventDefault(); submit() }}
      noValidate
      aria-label="Ask a question"
    >
      <div className="reader-composer-box">
        <textarea
          aria-label="Ask a question"
          ref={textareaRef}
          className="reader-textarea"
          value={value}
          onChange={(event) => setValue(event.target.value)}
          onKeyDown={handleTextareaKeyDown}
          placeholder="Ask a question…"
          rows={1}
          aria-keyshortcuts="Enter"
        />

        {activeChips.length > 0 && (
          <div className="reader-chips" role="group" aria-label="Active query options">
            {activeChips.map((chip) => (
              <button
                key={chip.label}
                type="button"
                className="reader-chip"
                onClick={() => { chip.remove(); optionsTriggerRef.current?.focus() }}
                aria-label={'Remove ' + chip.label.toLowerCase()}
              >
                <span>{chip.label}</span>
                <svg className="reader-chip-icon" viewBox="0 0 12 12" fill="none" aria-hidden="true">
                  <path d="M3 3l6 6M9 3L3 9" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
                </svg>
              </button>
            ))}
          </div>
        )}

        <div className="reader-toolbar">
          <div className="reader-controls">
            <div className="reader-segmented" role="group" aria-label="Answer mode">
              {ANSWER_MODES.map(mode => (
                <button key={mode.value} type="button" className="reader-segment-btn"
                  aria-pressed={queryMode === mode.value}
                  onClick={() => onOptionsChange({ ...options, queryMode: mode.value })}>
                  {mode.label}
                </button>
              ))}
            </div>

            <div ref={optionsRef}>
              <button
                ref={optionsTriggerRef}
                type="button"
                className={`reader-options-trigger${activeChips.length ? ' reader-options-trigger--active' : ''}`}
                aria-expanded={showOptions}
                aria-controls={optionsPanelId}
                onClick={() => setShowOptions(!showOptions)}
              >
                <svg className="reader-icon" viewBox="0 0 16 16" fill="none" aria-hidden="true">
                  <path d="M2.5 4.5h11M2.5 11.5h11" stroke="currentColor" strokeWidth="1.35" strokeLinecap="round" />
                  <circle cx="6" cy="4.5" r="1.5" fill="var(--surface)" stroke="currentColor" strokeWidth="1.35" />
                  <circle cx="10.5" cy="11.5" r="1.5" fill="var(--surface)" stroke="currentColor" strokeWidth="1.35" />
                </svg>
                <span>Sources</span>
              </button>

              {showOptions && (
                <div
                  id={optionsPanelId}
                  ref={panelRef}
                  className="reader-options-panel"
                  role="region"
                  aria-label="Source options"
                >
                  <label className="reader-all-documents">
                    <span id={baseId + '-all'}>Include all documents</span>
                    <input type="checkbox" aria-labelledby={baseId + '-all'} aria-describedby={sourceHintId}
                      checked={pdfRanking === 'all'}
                      onChange={event => onOptionsChange({ ...options, pdfRanking: event.currentTarget.checked ? 'all' : 'auto' })} />
                    <span id={sourceHintId} className="reader-options-hint" aria-live="polite">
                      {PDF_RANKING[pdfRanking].description}
                    </span>
                  </label>
                  <details className="reader-advanced">
                    <summary>Advanced</summary>
                    <div className="reader-options-row">
                      <label htmlFor={routingId}>Search method</label>
                      <select id={routingId} className="reader-select" value={routingMode}
                        onChange={(event) => onOptionsChange({ ...options, routingMode: event.target.value as RoutingMode })}>
                        {Object.entries(ROUTING_LABELS).map(([value, label]) => <option key={value} value={value}>{label}</option>)}
                      </select>
                    </div>
                    {pdfRanking !== 'all' && <div className="reader-options-row">
                      <label htmlFor={pdfRankingId}>Passage ranking</label>
                      <select id={pdfRankingId} className="reader-select" value={pdfRanking} aria-describedby={sourceHintId}
                        onChange={(event) => onOptionsChange({ ...options, pdfRanking: event.currentTarget.value as PdfRanking })}>
                        {(['auto', 'relevance', 'balanced'] as const).map(value =>
                          <option key={value} value={value}>{PDF_RANKING[value].label}</option>)}
                      </select>
                    </div>}
                    <div className="reader-options-row reader-options-row--range">
                      <div className="reader-options-range-head">
                        <label htmlFor={relevancyId}>Minimum relevance</label>
                        <span className="reader-options-value">{relevancyLabel}</span>
                      </div>
                      <input id={relevancyId} type="range" className="reader-range" min={0} max={100} step={5}
                        value={relevancyPercent} aria-valuetext={relevancyLabel}
                        onChange={(event) => onOptionsChange({ ...options, minRelevancy: event.currentTarget.valueAsNumber / 100 })} />
                    </div>
                    <div className="reader-options-row">
                      <label htmlFor={maxSourcesId}>Max passages</label>
                      <input id={maxSourcesId} type="number" className="reader-number-input" inputMode="numeric"
                        min={1} max={50} step={1} placeholder="Any" value={maxSources ?? ''}
                        onChange={handleMaxSourcesChange}
                        onKeyDown={(event) => { if (event.key === 'Enter') event.preventDefault() }} />
                    </div>
                  </details>
                </div>
              )}
            </div>
          </div>

          <button
            type="submit"
            className="reader-send"
            disabled={!value.trim() || loading}
            aria-label="Send question"
            aria-busy={loading || undefined}
            title="Send question"
          >
            {loading ? (
              <svg className="reader-spinner" viewBox="0 0 16 16" fill="none" aria-hidden="true">
                <circle cx="8" cy="8" r="5.5" stroke="currentColor" strokeWidth="1.75" strokeOpacity="0.25" />
                <path d="M13.5 8A5.5 5.5 0 0 0 8 2.5" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" />
              </svg>
            ) : (
              <svg className="reader-icon" viewBox="0 0 16 16" fill="none" aria-hidden="true">
                <path d="M8 12.5V3.5M4 7.5L8 3.5L12 7.5" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
              </svg>
            )}
          </button>
        </div>
      </div>
    </form>
  )
}
