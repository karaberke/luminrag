import { useEffect, useMemo, useState } from 'react'
import Modal from './Modal'
import { connectOpenRouter, getLlmSettings, MODEL_DEFAULTS, PROVIDER_DETAILS, saveLlmSettings, type LlmProvider } from '../utils/settings'
import { errorMessage } from '../utils/api'
import { MODEL_PRESETS, openRouterModels, type ModelOption } from '../utils/modelCatalog'

interface Props { onClose: () => void; hosted?: boolean; required?: boolean }

const PROVIDERS: LlmProvider[] = ['openrouter', 'openai', 'anthropic', 'ollama_cloud', 'ollama']

function modelLabel(model: ModelOption) {
  const label = `${model.name} · ${model.id}`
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
  const [models, setModels] = useState<ModelOption[]>([])
  const [modelSearch, setModelSearch] = useState('')
  const [catalogStatus, setCatalogStatus] = useState<'loading' | 'ready' | 'unavailable'>('loading')
  const [error, setError] = useState<string | null>(null)
  const [saving, setSaving] = useState(false)
  const secure = window.isSecureContext || ['localhost', '127.0.0.1'].includes(window.location.hostname)
  useEffect(() => {
    if (!customize || settings.provider !== 'openrouter') return
    let active = true
    openRouterModels().then((result) => { if (active) { setModels(result); setCatalogStatus('ready') } })
      .catch(() => { if (active) setCatalogStatus('unavailable') })
    return () => { active = false }
  }, [settings.provider, customize])

  const chooseProvider = (provider: LlmProvider) => {
    if (provider === settings.provider) return
    setSettings({ provider, key: '', ...MODEL_DEFAULTS[provider] })
    setModelSearch('')
    setError(null)
    if (provider === 'openrouter') setCatalogStatus('loading')
  }
  const options = settings.provider === 'openrouter' && models.length ? models : MODEL_PRESETS[settings.provider]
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
      if (!fastModel || !smartModel) throw new Error('Choose a fast model and a smart model.')
      await saveLlmSettings({ ...settings, key, fastModel, smartModel })
      onClose()
    } catch (cause) { setError(errorMessage(cause)) }
    finally { setSaving(false) }
  }
  const fastModel = options.find((candidate) => candidate.id === settings.fastModel)
  const lacksVision = fastModel?.architecture?.input_modalities && !fastModel.architecture.input_modalities.includes('image')
  const lacksStructuredOutput = fastModel?.supported_parameters && !fastModel.supported_parameters.some((value) => value === 'structured_outputs' || value === 'response_format')

  const provider = PROVIDER_DETAILS[settings.provider]
  const catalogDescription = settings.provider === 'openrouter' ? {
    loading: 'Loading the catalog. Presets are available.',
    unavailable: 'Catalog unavailable. Use a preset or enter a model ID.',
    ready: `${options.length} text models in the live catalog.`,
  }[catalogStatus] : `${options.length} presets.`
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
            onChange={event => setSettings({ ...settings, key: event.target.value })} />
        </label>
        <p>Your key stays in this tab’s memory. Reconnect after refreshing. Your provider receives the context it needs and bills your account.</p>
      </>}
      {settings.provider === 'openai' && <p>API usage is billed separately from ChatGPT. <a href="https://platform.openai.com/api-keys" target="_blank" rel="noreferrer">Get an OpenAI key</a></p>}
      {settings.provider === 'ollama_cloud' && <p>Ollama Cloud uses your account allowance. <a href="https://ollama.com/settings/keys" target="_blank" rel="noreferrer">Get a key</a> · <a href="https://docs.ollama.com/cloud" target="_blank" rel="noreferrer">Setup guide</a></p>}
      <details className="model-settings" onToggle={event => setCustomize(event.currentTarget.open)}>
        <summary>Customize models</summary>
        {customize && <div className="model-fields">
          <label>Search models<input type="search" placeholder="Name or model ID" value={modelSearch} onChange={event => setModelSearch(event.target.value)} /></label>
          <p role="status">{catalogDescription}
            {matchingModels.length > 80 && ' Showing the first 80 matches.'}</p>
          {(['fastModel', 'smartModel'] as const).map(field => {
            const name = field === 'fastModel' ? 'Fast' : 'Smart'
            return <fieldset key={field}>
              <legend>{name} model</legend>
              <p>{field === 'fastModel' ? 'Extraction, routing and verification' : 'Answers and explanations'}</p>
              <select aria-label={`Choose ${name.toLowerCase()} model`} value="" onChange={event => { if (event.target.value) setSettings({ ...settings, [field]: event.target.value }) }}>
                <option value="">Choose from {matchingModels.length} models…</option>
                {shownModels.map(model => <option key={model.id} value={model.id}>{modelLabel(model)}</option>)}
              </select>
              <input id={`lumin-${field}`} aria-label={`${name} model ID`} value={settings[field]} onChange={event => setSettings({ ...settings, [field]: event.target.value })} spellCheck={false} />
            </fieldset>
          })}
          {lacksVision && <p>This fast model does not accept images. Choose a vision model to caption diagrams and image uploads.</p>}
          {lacksStructuredOutput && <p>Choose a fast model with JSON output support for reliable extraction.</p>}
          <p><a href={provider.modelsUrl} target="_blank" rel="noreferrer">Check model access and pricing</a></p>
        </div>}
      </details>
      {error && <p role="alert">{error}</p>}
      <button className="primary-action" disabled={saving || !secure}>{saving ? 'Saving…' : required ? 'Connect provider' : 'Save settings'}</button>
    </form>
    <footer>Materials are saved in this browser and processed on the server. <a href="https://github.com/karaberke/luminrag" target="_blank" rel="noreferrer">AGPL-3.0 source</a></footer>
  </Modal>
}
