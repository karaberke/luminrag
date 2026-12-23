import BrandMark from './BrandMark'

export function ReaderBrand() {
  return <>
    <div className="reader-brand">
      <BrandMark />
      <span className="reader-wordmark">LuminRAG</span>
    </div>
    <span className="reader-vdivider" aria-hidden="true" />
  </>
}

export function GraphButton({ open, disabled, onClick }: { open: boolean; disabled?: boolean; onClick: () => void }) {
  return <button type="button" className="reader-btn reader-btn-secondary" aria-label="Graph"
    aria-pressed={open} disabled={disabled} onClick={event => {
      event.currentTarget.focus({ preventScroll: true })
      onClick()
    }}>
    <svg className="reader-icon" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" focusable="false">
      <circle cx="8" cy="3.75" r="1.5" />
      <circle cx="3.75" cy="11.75" r="1.5" />
      <circle cx="12.25" cy="11.75" r="1.5" />
      <path d="M7.2 5.1L4.55 10.4M8.8 5.1l2.65 5.3M5.25 11.75h5.5" />
    </svg>
    Graph
  </button>
}
