import { useEffect, useMemo, useState } from 'react'
import Modal from './Modal'
import { catalogNeedsKey, connectOpenRouter, getLlmSettings, MODEL_DEFAULTS, PROVIDER_DETAILS, saveLlmSettings, type LlmProvider } from '../utils/settings'
import { ApiError, errorMessage } from '../utils/api'
import { presetModels, providerModels, type ModelOption } from '../utils/modelCatalog'

interface Props { onClose: () => void; hosted?: boolean; required?: boolean }

const PROVIDERS: LlmProvider[] = ['openrouter', 'openai', 'anthropic', 'ollama_cloud', 'ollama']

function catalogRequest(provider: LlmProvider, key: string, refresh = false) {
  return { provider, key: catalogNeedsKey(provider) ? key.trim() : '', refresh }
}

function modelLabel(model: ModelOption) {
  const label = model.name === model.id ? model.id : `${model.name} · ${model.id}`
  const inputs = model.architecture?.input_modalities
  if (!inputs) return label
  return `${label} · ${inputs.includes('image') ? 'images' : 'text only'}`
}

export default function SettingsModal({ onClose, hosted = true, required = false }: Props) {
  const [customize, setCustomize] = useState(false)
  const [settings, setSettings] = useState(() => {
    const saved = getLlmSettings()
    if (hosted && saved.provider === 'ollama') return { provider: 'openrouter' as const, key: '', ...MODEL_DEFAULTS.openrouter }
    return saved
  })
  const [request, setRequest] = useState(() => catalogRequest(settings.provider, settings.key))
  const [catalog, setCatalog] = useState<{ request: typeof request; models?: ModelOption[]; error?: string }>()
  const [modelSearch, setModelSearch] = useState('')
  const [error, setError] = useState<string | null>(null)
  const [saving, setSaving] = useState(false)
  const secure = window.isSecureContext || ['localhost', '127.0.0.1'].includes(window.location.hostname)
  const needsKey = catalogNeedsKey(request.provider)
  const canLoad = !needsKey || (secure && !!request.key)
  useEffect(() => {
    if (!customize || !canLoad) return
    const controller = new AbortController()
    providerModels(request.provider, request.key, controller.signal, request.refresh).then(
      models => { if (!controller.signal.aborted) setCatalog({ request, models }) },
      cause => {
        if (controller.signal.aborted) return
        const accessDenied = !!request.key && cause instanceof ApiError && cause.status === 403 && cause.detail === 'The provider denied access to its model list.'
        setCatalog({ request, error: accessDenied
          ? 'Your API key needs permission to list models. You can still choose a preset or enter a model ID.'
          : 'Catalog unavailable. Use a preset or enter a model ID.' })
      },
    )
    return () => controller.abort()
  }, [request, customize, canLoad])

  const chooseProvider = (provider: LlmProvider) => {
    if (provider === settings.provider) return
    const saved = getLlmSettings()
    const next = saved.provider === provider ? saved : { provider, key: '', ...MODEL_DEFAULTS[provider] }
    setSettings(next)
    setRequest(catalogRequest(provider, next.key))
    setModelSearch('')
    setError(null)
  }
  const currentCatalog = catalog?.request === request ? catalog : undefined
  const liveModels = currentCatalog?.models
  const presets = useMemo(() => presetModels(settings.provider), [settings.provider])
  const emptyCatalog = liveModels?.length === 0 && settings.provider !== 'ollama'
  const options = liveModels && !emptyCatalog ? liveModels : presets
  const matchingModels = useMemo(() => {
    const query = modelSearch.trim().toLowerCase()
    return query ? options.filter((model) => `${model.name} ${model.id}`.toLowerCase().includes(query)) : options
  }, [options, modelSearch])
  // The search covers the entire catalog, while native menus stay quick on phones.
  const shownModels = matchingModels.slice(0, 80)
  const save = async () => {
    setSaving(true)
    setError(null)
    try {
      const key = settings.key.trim()
      const fastModel = settings.fastModel.trim()
      const smartModel = settings.smartModel.trim()
      if (!secure) throw new Error('Use HTTPS before entering an API key.')
      if (settings.provider === 'ollama_cloud' && !key) throw new Error('Enter your Ollama Cloud API key to continue.')
      if (hosted && (!key || settings.provider === 'ollama')) throw new Error('Connect OpenRouter, OpenAI, Anthropic or Ollama Cloud to continue.')
      if (!fastModel || !smartModel) throw new Error('Choose a processing model and a default answer model.')
      await saveLlmSettings({ ...settings, key, fastModel, smartModel })
      onClose()
    } catch (cause) { setError(errorMessage(cause)) }
    finally { setSaving(false) }
  }
  const fastModel = liveModels?.find((candidate) => candidate.id === settings.fastModel) ?? presets.find((candidate) => candidate.id === settings.fastModel)
  const lacksVision = fastModel?.architecture?.input_modalities && !fastModel.architecture.input_modalities.includes('image')
  const lacksStructuredOutput = fastModel?.supported_parameters && !fastModel.supported_parameters.some((value) => value === 'structured_outputs' || value === 'response_format')

  const provider = PROVIDER_DETAILS[settings.provider]
  let catalogDescription = 'Loading the catalog. Presets are available.'
  if (!canLoad) catalogDescription = settings.key.trim()
    ? 'Select Load models to check this key.'
    : 'Use a preset or enter your API key to load available models.'
  else if (currentCatalog?.error) catalogDescription = currentCatalog.error
  else if (emptyCatalog) catalogDescription = 'No compatible models returned. Showing presets. Check access with your provider.'
  else if (liveModels) {
    const noun = liveModels.length === 1 ? 'model' : 'models'
    catalogDescription = settings.provider === 'ollama'
      ? `${liveModels.length} installed chat ${noun} on this Ollama server.`
      : needsKey
        ? `${liveModels.length} text ${noun} for this API key.`
        : `${liveModels.length} text ${noun} in the public catalog.`
  }
  return <Modal onClose={onClose} labelledBy="settings-title" className="settings-dialog">
    <header className="dialog-header">
      <h2 id="settings-title">{required ? 'Connect AI' : 'AI settings'}</h2>
      <button onClick={onClose} aria-label="Close settings">Close</button>
    </header>
    <form onSubmit={event => { event.preventDefault(); void save() }}>
      <label>Provider
        <select value={settings.provider} onChange={event => chooseProvider(event.target.value as LlmProvider)}>
          {PROVIDERS.filter(id => !hosted || id !== 'ollama').map(id =>
            <option value={id} key={id}>{PROVIDER_DETAILS[id].name}</option>)}
        </select>
      </label>
      {settings.provider === 'openrouter' && <button type="button" className="secondary-action" disabled={!secure}
        onClick={() => connectOpenRouter().catch(cause => setError(errorMessage(cause)))}>Connect with OpenRouter</button>}
      {!secure && <p role="alert">Open this app over HTTPS to connect a provider.</p>}
      {settings.provider !== 'ollama' && <>
        <label>{settings.provider === 'openrouter' ? 'Or enter an OpenRouter API key' : `${provider.name} API key`}
          <input type="password" disabled={!secure} autoComplete="off" spellCheck={false} value={settings.key}
            onChange={event => {
              setSettings({ ...settings, key: event.target.value })
              if (request.key) setRequest(catalogRequest(settings.provider, ''))
            }} />
        </label>
        <p>Your key stays in this tab’s memory. Reconnect after refreshing. Your provider receives the context it needs and bills your account.</p>
      </>}
      {settings.provider === 'openai' && <p>API usage is billed separately from ChatGPT. <a href="https://platform.openai.com/api-keys" target="_blank" rel="noreferrer">Get an OpenAI key</a></p>}
      {settings.provider === 'ollama_cloud' && <p>Ollama Cloud uses your account allowance. <a href="https://ollama.com/settings/keys" target="_blank" rel="noreferrer">Get a key</a> · <a href="https://docs.ollama.com/cloud" target="_blank" rel="noreferrer">Setup guide</a></p>}
      <details className="model-settings" onToggle={event => {
        const open = event.currentTarget.open
        setCustomize(open)
        if (open) setRequest(catalogRequest(settings.provider, settings.key))
      }}>
        <summary>Customize models</summary>
        {customize && <div className="model-fields">
          <label>Search models<input type="search" placeholder="Name or model ID" value={modelSearch} onChange={event => setModelSearch(event.target.value)} /></label>
          <p role="status">{catalogDescription}
            {matchingModels.length > 80 && ' Showing the first 80 matches.'}
            {modelSearch.trim() && !matchingModels.length && ' No matching models.'}</p>
          <button type="button" className="secondary-action"
            disabled={(canLoad && !currentCatalog) || (needsKey && (!secure || !settings.key.trim()))}
            onClick={() => setRequest(catalogRequest(settings.provider, settings.key, Boolean(liveModels)))}>
            {liveModels ? 'Refresh models' : 'Load models'}
          </button>
          {(['fastModel', 'smartModel'] as const).map(field => {
            const name = field === 'fastModel' ? 'Processing' : 'Default answer'
            const id = settings[field].trim()
            const selected = options.find(model => model.id === id)
            const visible = selected && shownModels.includes(selected)
            return <fieldset key={field}>
              <legend>{name} model</legend>
              <p>{field === 'fastModel' ? 'Reads files, routes questions and verifies answers.' : 'You can switch models beside the question box.'}</p>
              <select aria-label={`Choose ${name.toLowerCase()} model`} value={visible ? id : ''}
                disabled={!shownModels.length} onChange={event => setSettings({ ...settings, [field]: event.target.value })}>
                <option value="" disabled>{selected && !visible ? modelLabel(selected) : 'Choose a model…'}</option>
                {shownModels.map(model => <option key={model.id} value={model.id}>{modelLabel(model)}</option>)}
              </select>
              <input id={`lumin-${field}`} aria-label={`${name} model ID`} value={settings[field]} onChange={event => setSettings({ ...settings, [field]: event.target.value })} spellCheck={false} />
              {liveModels?.length && id && !selected
                ? <p>This ID isn’t in the current list. Check access or choose a listed model.</p> : null}
            </fieldset>
          })}
          {lacksVision && <p>This processing model does not accept images. Choose a vision model to caption diagrams and image uploads.</p>}
          {lacksStructuredOutput && <p>Choose a processing model with JSON output support for reliable extraction.</p>}
          <p><a href={provider.modelsUrl} target="_blank" rel="noreferrer">Check model access and pricing</a></p>
        </div>}
      </details>
      {error && <p role="alert">{error}</p>}
      <button className="primary-action" disabled={saving || !secure}>{saving ? 'Saving…' : required ? 'Connect provider' : 'Save settings'}</button>
    </form>
    <footer>Materials are saved in this browser and processed on the server. <a href="https://github.com/karaberke/luminrag" target="_blank" rel="noreferrer">AGPL-3.0 source</a></footer>
  </Modal>
}
