import { useEffect, useId, useLayoutEffect, useMemo, useRef, useState, type KeyboardEvent } from 'react'
import { presetModels, providerModels, type ModelOption } from '../utils/modelCatalog'
import { catalogNeedsKey, getLlmConnectionId, getLlmSettings, PROVIDER_DETAILS, type LlmProvider } from '../utils/settings'
import { useComposerPanel } from './useComposerPanel'
import './controls.css'
import './AnswerModelPicker.css'

interface Props {
  provider: LlmProvider
  current: string
  onChange: (id: string) => void
  disabled: boolean
}

function suggestedModels(models: ModelOption[]) {
  // Give different OpenRouter providers a place before showing more variants.
  const families = new Map<string, ModelOption>()
  for (const model of models) {
    const family = model.id.split('/')[0]
    if (!families.has(family)) families.set(family, model)
    if (families.size === 4) break
  }
  const suggestions = new Map<string, ModelOption>()
  for (const model of [...families.values(), ...models.slice(0, 4)]) {
    suggestions.set(model.id, model)
    if (suggestions.size === 4) break
  }
  return [...suggestions.values()]
}

export default function AnswerModelPicker(props: Props) {
  // A catalog loaded with one connection may not be available on the next.
  return <ModelPicker key={`${props.provider}-${getLlmConnectionId() ?? 'local'}`} {...props} />
}

function ModelPicker({ provider, current, onChange, disabled }: Props) {
  const trigger = useRef<HTMLButtonElement>(null)
  const panel = useRef<HTMLDivElement>(null)
  const search = useRef<HTMLInputElement>(null)
  const request = useRef<AbortController | null>(null)
  const panelId = useId()
  const settings = getLlmSettings()
  const defaultModel = settings.provider === provider ? settings.smartModel : current
  const [view, setView] = useState<'closed' | 'short' | 'more'>('closed')
  const [filter, setFilter] = useState('')
  const [catalog, setCatalog] = useState<ModelOption[]>()
  const [loading, setLoading] = useState(false)
  const [notice, setNotice] = useState('')
  const open = view !== 'closed' && !disabled
  const more = view === 'more'
  const providerName = PROVIDER_DETAILS[provider].name
  useComposerPanel(open, trigger, panel)

  const models = useMemo(() => {
    const choices = new Map([current, defaultModel].map(id => [id, { id, name: id }]))
    const available = catalog?.length || provider === 'ollama' ? catalog ?? [] : presetModels(provider)
    for (const model of available) choices.set(model.id, model)
    return [...choices.values()]
  }, [current, defaultModel, provider, catalog])
  const term = filter.trim().toLowerCase()
  const matches = more
    ? models.filter(model => `${model.name} ${model.id}`.toLowerCase().includes(term))
    : suggestedModels(models)

  useEffect(() => () => request.current?.abort(), [])
  useEffect(() => {
    if (!open) return
    const outside = (event: Event) => {
      const target = event.target as Node
      if (!trigger.current?.contains(target) && !panel.current?.contains(target)) setView('closed')
    }
    document.addEventListener('pointerdown', outside)
    document.addEventListener('focusin', outside)
    return () => {
      document.removeEventListener('pointerdown', outside)
      document.removeEventListener('focusin', outside)
    }
  }, [open])

  useLayoutEffect(() => {
    if (!open) return
    const focus = more ? search.current : panel.current?.querySelector<HTMLButtonElement>('[aria-pressed="true"]')
    focus?.focus({ preventScroll: true })
    if (panel.current) panel.current.scrollTop = 0
  }, [open, more])

  async function loadCatalog(refresh = false) {
    const settings = getLlmSettings()
    const key = catalogNeedsKey(provider) && settings.provider === provider ? settings.key : ''
    if (catalogNeedsKey(provider) && !key) {
      setNotice(`Connect ${providerName} in AI settings to load more models.`)
      return
    }
    const controller = new AbortController()
    request.current = controller
    setLoading(true)
    setNotice('')
    try {
      const result = await providerModels(provider, key, controller.signal, refresh)
      if (controller.signal.aborted) return
      setCatalog(result)
      if (!result.length) setNotice(provider === 'ollama' ? 'No installed models found.' : `${providerName} returned no models. Showing presets.`)
    } catch {
      if (!controller.signal.aborted) setNotice(`Couldn’t load models from ${providerName}. Try refreshing.`)
    } finally {
      if (!controller.signal.aborted) setLoading(false)
    }
  }

  function close() {
    setView('closed')
    trigger.current?.focus({ preventScroll: true })
  }

  function handleKey(event: KeyboardEvent<HTMLDivElement>) {
    if (!open || event.nativeEvent.isComposing) return
    if (event.key === 'Escape') {
      event.preventDefault()
      event.stopPropagation()
      close()
    } else if (event.key === 'Enter' && event.target === search.current) {
      event.preventDefault()
      panel.current?.querySelector<HTMLButtonElement>('[aria-pressed]')?.click()
    } else if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
      event.preventDefault()
      const choices = panel.current?.querySelectorAll<HTMLButtonElement>('[aria-pressed]')
      if (!choices?.length) return
      const index = [...choices].indexOf(event.target as HTMLButtonElement)
      const next = event.key === 'ArrowDown' ? index + 1 : Math.max(0, index) - 1
      choices[(next + choices.length) % choices.length].focus()
    }
  }

  return <div className="reader-model-picker" onKeyDown={handleKey}>
    <button ref={trigger} type="button" className="reader-btn reader-model-trigger" disabled={disabled}
      aria-label={`Answer model: ${models[0].name}`} title={current} aria-expanded={open} aria-controls={panelId}
      onClick={() => setView(open ? 'closed' : 'short')}>
      <span>{models[0].name}</span>
      <svg className="reader-chevron" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.5" aria-hidden="true">
        <path d="M4 6l4 4 4-4" />
      </svg>
    </button>
    {open && <div ref={panel} id={panelId} className="reader-panel reader-model-panel" role="region" aria-label="Answer models">
      <div className="reader-model-header">
        <span className="reader-section-label">{providerName}</span>
        {more && <button className="reader-btn reader-btn-sm" type="button" disabled={loading}
          onClick={() => void loadCatalog(true)}>{loading ? 'Loading…' : 'Refresh'}</button>}
      </div>
      {more && <input ref={search} className="reader-input" type="search" aria-label="Search models" placeholder="Search models"
        value={filter} onChange={event => setFilter(event.currentTarget.value)} />}
      {more && <div className="reader-model-status" role="status">
        {notice || (!matches.length && !loading ? 'No matching models.' : matches.length > 80 ? 'Showing 80 matches. Search to narrow the list.' : '')}
      </div>}
      <div className="reader-model-list">
        {matches.slice(0, 80).map(model => (
          <button key={model.id} type="button" className="reader-menu-item reader-model-option" title={model.id}
            aria-pressed={model.id === current} onClick={() => { if (model.id !== current) onChange(model.id); close() }}>
            <span>{model.name}{more && model.name !== model.id && <small>{model.id}</small>}</span>
            {model.id === current && <svg className="reader-icon" viewBox="0 0 16 16" fill="none" stroke="currentColor"
              strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d="M3 8l3 3 7-7" /></svg>}
          </button>
        ))}
      </div>
      {!more && <button className="reader-menu-item reader-model-more" type="button" onClick={() => {
        setFilter('')
        setView('more')
        if (!catalog && !loading) void loadCatalog()
      }}>More models</button>}
    </div>}
  </div>
}
