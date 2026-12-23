import { useEffect, useId, useRef, useState } from 'react'
import { activeWorkspaceId, db, hasPersistentStorage, requestPersistentStorage, type WorkspaceRecord } from '../storage/db'
import { exportWorkspace, switchWorkspace } from '../utils/workspaces'
import { errorMessage } from '../utils/api'
import BrandMark from './BrandMark'
import { useTheme } from '../theme'
import { readingSizes } from '../hooks/useReadingSize'
import './controls.css'

type Props = {
  disabled?: boolean
  canLeaveFailedSelection?: boolean
  onSettings: () => void
  onExamples: () => void
  onAddMaterials: () => void
  onToggleGraph: () => void
  readingSize: number
  onReadingSizeChange: (size: number) => void
  graphOpen: boolean
  onClearConversation: () => void
  onClearKnowledgeBase: () => void
  onDisconnect?: () => void
}

type OpenMenu = 'workspace' | 'more' | null

export default function WorkspaceToolbar({
  disabled = false,
  canLeaveFailedSelection = false,
  onSettings,
  onExamples,
  onAddMaterials,
  onToggleGraph,
  graphOpen,
  readingSize,
  onReadingSizeChange,
  onClearConversation,
  onClearKnowledgeBase,
  onDisconnect,
}: Props) {
  const { theme, toggleTheme } = useTheme()
  const [workspaces, setWorkspaces] = useState<WorkspaceRecord[]>([])
  const [current, setCurrent] = useState(activeWorkspaceId)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [newName, setNewName] = useState<string | null>(null)
  const [protectedStorage, setProtectedStorage] = useState(hasPersistentStorage)
  const [openMenu, setOpenMenu] = useState<OpenMenu>(null)

  const fileRef = useRef<HTMLInputElement>(null)
  const workspaceContainerRef = useRef<HTMLDivElement>(null)
  const moreContainerRef = useRef<HTMLDivElement>(null)
  const workspaceTriggerRef = useRef<HTMLButtonElement>(null)
  const moreTriggerRef = useRef<HTMLButtonElement>(null)
  const newKbButtonRef = useRef<HTMLButtonElement>(null)

  const workspacePanelId = useId()
  const morePanelId = useId()
  const selectId = useId()

  useEffect(() => {
    const refresh = () => {
      db.workspaces.toArray().then(setWorkspaces).catch(() => {})
      setCurrent(activeWorkspaceId())
    }
    const storageStatus = () => setProtectedStorage(hasPersistentStorage())
    refresh()
    window.addEventListener('lumin-workspace-changed', refresh)
    window.addEventListener('lumin-workspaces-updated', refresh)
    window.addEventListener('lumin-storage-status', storageStatus)
    return () => {
      window.removeEventListener('lumin-workspace-changed', refresh)
      window.removeEventListener('lumin-workspaces-updated', refresh)
      window.removeEventListener('lumin-storage-status', storageStatus)
    }
  }, [])

  useEffect(() => {
    if (!openMenu) return
    const activeContainer = openMenu === 'workspace' ? workspaceContainerRef.current : moreContainerRef.current
    const activeTrigger = openMenu === 'workspace' ? workspaceTriggerRef.current : moreTriggerRef.current

    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key !== 'Escape' || event.isComposing) return
      event.preventDefault()
      event.stopPropagation()
      setOpenMenu(null)
      activeTrigger?.focus()
    }

    const closeOutside = (event: Event) => {
      if (!activeContainer?.contains(event.target as Node)) setOpenMenu(null)
    }

    document.addEventListener('keydown', handleKeyDown)
    document.addEventListener('pointerdown', closeOutside)
    document.addEventListener('focusin', closeOutside)
    return () => {
      document.removeEventListener('keydown', handleKeyDown)
      document.removeEventListener('pointerdown', closeOutside)
      document.removeEventListener('focusin', closeOutside)
    }
  }, [openMenu])

  const run = async (operation: () => Promise<unknown>) => {
    setBusy(true)
    setError(null)
    try {
      await operation()
    } catch (cause) {
      setError(errorMessage(cause))
    } finally {
      setBusy(false)
    }
  }

  const runExternalAction = (action: () => void) => {
    const trigger = openMenu === 'more' ? moreTriggerRef.current : workspaceTriggerRef.current
    trigger?.focus()
    setOpenMenu(null)
    action()
  }

  const activeWorkspace = workspaces.find((workspace) => workspace.id === current)
  const currentName = activeWorkspace?.name || 'Knowledge base'
  const selectDisabled = busy || (disabled && !canLeaveFailedSelection)
  const workspaceActionsDisabled = busy || disabled
  const storageText = busy
    ? 'Working…'
    : protectedStorage
      ? 'Protected local storage · export a backup'
      : 'Browser may clear data · export a backup'

  return (
    <header className="reader-header" aria-busy={busy || undefined}>
      <div className="reader-bar">
        <div className="reader-start">
          <div className="reader-brand">
            <BrandMark />
            <span className="reader-wordmark">LuminRAG</span>
          </div>

          <span className="reader-vdivider" aria-hidden="true" />

          <div ref={workspaceContainerRef} className="reader-disclosure">
            <button
              ref={workspaceTriggerRef}
              type="button"
              className="reader-ws-trigger"
              aria-label={`Knowledge base: ${currentName}`}
              aria-expanded={openMenu === 'workspace'}
              aria-controls={workspacePanelId}
              onClick={() => setOpenMenu(openMenu === 'workspace' ? null : 'workspace')}
            >
              {busy && <span className="reader-busy-dot" aria-hidden="true" />}
              <span className="reader-ws-name">{currentName}</span>
              <svg className="reader-chevron" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" focusable="false">
                <path d="M4.5 6.25L8 9.75l3.5-3.5" />
              </svg>
            </button>

            {openMenu === 'workspace' && (
              <div id={workspacePanelId} role="region" aria-label="Knowledge base options" className="reader-panel reader-panel-start">
                <div className="reader-section">
                  <label htmlFor={selectId} className="reader-section-label">Knowledge base</label>
                  <select id={selectId} aria-label="Knowledge base" className="reader-select"
                    value={current} disabled={selectDisabled}
                    onChange={(event) => {
                      const id = event.currentTarget.value
                      void run(() => switchWorkspace({ id }))
                    }}>
                    {workspaces.map((workspace) => <option key={workspace.id} value={workspace.id}>{workspace.name}</option>)}
                  </select>
                  {newName === null ? (
                    <button ref={newKbButtonRef} className="reader-menu-item" disabled={workspaceActionsDisabled}
                      onClick={() => setNewName('New knowledge base')}>New knowledge base</button>
                  ) : (
                    <form className="reader-create-form" onSubmit={(event) => {
                      event.preventDefault()
                      const name = newName.trim()
                      if (!name || workspaceActionsDisabled) return
                      void run(async () => {
                        await switchWorkspace({ name: name.slice(0, 100) })
                        setNewName(null)
                        workspaceTriggerRef.current?.focus()
                      })
                    }}>
                      <input autoFocus aria-label="Knowledge base name" className="reader-input"
                        value={newName} disabled={workspaceActionsDisabled} maxLength={100}
                        onChange={(event) => setNewName(event.target.value)} />
                      <div className="reader-create-actions">
                        <button className="reader-btn reader-btn-primary reader-btn-sm"
                          disabled={workspaceActionsDisabled || !newName.trim()}>Create</button>
                        <button type="button" className="reader-btn reader-btn-ghost reader-btn-sm" onClick={() => {
                          setNewName(null)
                          window.requestAnimationFrame(() => newKbButtonRef.current?.focus())
                        }}>Cancel</button>
                      </div>
                    </form>
                  )}
                </div>
                <hr className="reader-menu-divider" />
                <div className="reader-section">
                  <button className="reader-menu-item" disabled={workspaceActionsDisabled}
                    onClick={() => void run(exportWorkspace)}>Export .lumin</button>
                  <button className="reader-menu-item" disabled={workspaceActionsDisabled}
                    onClick={() => runExternalAction(() => fileRef.current?.click())}>Import .lumin</button>
                </div>
                <hr className="reader-menu-divider" />
                <div className="reader-section">
                  <p className="reader-storage-status" role="status">{storageText}</p>
                  {!protectedStorage && <button className="reader-menu-item" disabled={busy}
                    onClick={() => void run(requestPersistentStorage)}>Protect browser storage</button>}
                </div>
                <hr className="reader-menu-divider" />
                <button className="reader-menu-item reader-menu-item-danger" disabled={workspaceActionsDisabled}
                  onClick={() => runExternalAction(onClearKnowledgeBase)}>Clear knowledge base</button>
              </div>
            )}
          </div>
        </div>

        <div className="reader-end">
          <button
            type="button"
            className="reader-btn reader-btn-primary"
            aria-label="Add materials"
            disabled={workspaceActionsDisabled}
            onClick={onAddMaterials}
          >
            <svg className="reader-icon" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" focusable="false">
              <path d="M8 3.25v9.5M3.25 8h9.5" />
            </svg>
            <span>Add<span className="reader-materials-suffix"> materials</span></span>
          </button>

          <button
            type="button"
            className="reader-btn reader-btn-secondary"
            aria-label="Graph"
            aria-pressed={graphOpen}
            disabled={disabled && !graphOpen}
            onClick={(event) => {
              event.currentTarget.focus({ preventScroll: true })
              onToggleGraph()
            }}
          >
            <svg className="reader-icon" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" focusable="false">
              <circle cx="8" cy="3.75" r="1.5" />
              <circle cx="3.75" cy="11.75" r="1.5" />
              <circle cx="12.25" cy="11.75" r="1.5" />
              <path d="M7.2 5.1L4.55 10.4M8.8 5.1l2.65 5.3M5.25 11.75h5.5" />
            </svg>
            Graph
          </button>

          <div ref={moreContainerRef} className="reader-disclosure">
            <button
              ref={moreTriggerRef}
              type="button"
              className="reader-btn reader-btn-icon"
              aria-label="More"
              aria-expanded={openMenu === 'more'}
              aria-controls={morePanelId}
              onClick={() => setOpenMenu(openMenu === 'more' ? null : 'more')}
            >
              <svg className="reader-icon" viewBox="0 0 16 16" fill="currentColor" aria-hidden="true" focusable="false">
                <circle cx="3.5" cy="8" r="1.15" />
                <circle cx="8" cy="8" r="1.15" />
                <circle cx="12.5" cy="8" r="1.15" />
              </svg>
            </button>

            {openMenu === 'more' && (
              <div id={morePanelId} role="region" aria-label="More options" className="reader-panel reader-panel-end">
                <label className="reader-menu-item reader-type-size">Reading size
                  <select aria-label="Reading text size" value={readingSize} onChange={event => onReadingSizeChange(Number(event.target.value))}>
                    {readingSizes.map(size => <option key={size} value={size}>{size}%</option>)}
                  </select>
                </label>
                <button className="reader-menu-item" onClick={() => runExternalAction(onSettings)}>AI settings</button>
                <button className="reader-menu-item" onClick={() => runExternalAction(onExamples)}>Explore examples</button>
                <button className="reader-menu-item" onClick={() => runExternalAction(toggleTheme)}>
                  {theme === 'dark' ? 'Light theme' : 'Dark theme'}
                </button>
                <hr className="reader-menu-divider" />
                <button className="reader-menu-item" disabled={workspaceActionsDisabled}
                  onClick={() => runExternalAction(onClearConversation)}>Clear conversation</button>
                {onDisconnect && <button className="reader-menu-item"
                  onClick={() => runExternalAction(onDisconnect)}>Disconnect</button>}
              </div>
            )}
          </div>
        </div>
      </div>

      <input
        ref={fileRef}
        hidden
        type="file"
        accept=".lumin,.zip"
        disabled={workspaceActionsDisabled}
        onChange={(event) => {
          const file = event.target.files?.[0]
          if (file && !workspaceActionsDisabled) {
            void run(() => switchWorkspace({ file }))
          }
          event.target.value = ''
        }}
      />

      {error && (
        <div role="alert" className="reader-alert">
          <span className="reader-alert-text">{error}</span>
          <button
            type="button"
            className="reader-alert-dismiss"
            aria-label="Dismiss error"
            onClick={() => setError(null)}
          >
            <svg className="reader-icon" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" focusable="false">
              <path d="M4.5 4.5l7 7M11.5 4.5l-7 7" />
            </svg>
          </button>
        </div>
      )}
    </header>
  )
}
