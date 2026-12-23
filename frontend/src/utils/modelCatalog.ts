import { apiJson } from './api'
import { catalogNeedsKey, MODEL_DEFAULTS, type LlmProvider } from './settings'

export interface ModelOption {
  id: string
  name: string
  architecture?: { input_modalities?: string[]; output_modalities?: string[] }
  supported_parameters?: string[]
}

const option = (id: string, name: string, vision: boolean): ModelOption => ({
  id, name,
  architecture: { input_modalities: vision ? ['text', 'image'] : ['text'], output_modalities: ['text'] },
})
const MODEL_PRESETS: Record<LlmProvider, ModelOption[]> = {
  openrouter: [
    option('anthropic/claude-haiku-5.5', 'Claude Haiku 5.5', true),
    option('anthropic/claude-sonnet-5.5', 'Claude Sonnet 5.5', true),
    option('anthropic/claude-sonnet-5.6', 'Claude Sonnet 5.6', true),
    option('anthropic/claude-opus-5.6', 'Claude Opus 5.6', true),
    option('anthropic/claude-fable-5.2', 'Claude Fable 5.2', true),
    option('openai/gpt-6-luna', 'GPT-6 Luna', true),
    option('openai/gpt-6.2-sol', 'GPT-6.2 Sol', true),
    option('openai/gpt-6.3-astra', 'GPT-6.3 Astra', true),
    option('deepseek/deepseek-v4.1-flash-1017', 'DeepSeek V4.1 Flash 1017', true),
  ],
  openai: [
    option('gpt-6-luna', 'GPT-6 Luna', true),
    option('gpt-6.2-sol', 'GPT-6.2 Sol', true),
    option('gpt-6.3-astra', 'GPT-6.3 Astra', true),
  ],
  anthropic: [
    option('claude-haiku-5-5', 'Claude Haiku 5.5', true),
    option('claude-sonnet-5-5', 'Claude Sonnet 5.5', true),
    option('claude-sonnet-5-6', 'Claude Sonnet 5.6', true),
    option('claude-opus-5-6', 'Claude Opus 5.6', true),
    option('claude-fable-5-2', 'Claude Fable 5.2', true),
  ],
  ollama_cloud: [
    option('deepseek-v4.1-flash:1017', 'DeepSeek V4.1 Flash 1017', true),
    option('glm-5.4', 'GLM-5.4', true),
    option('kimi-k3.1-pro', 'Kimi K3.1 Pro', true),
    option('minimax-m3.1-flash', 'MiniMax M3.1 Flash', true),
    option('gemma4:31b', 'Gemma 4 31B', true),
    option('gpt-oss:20b', 'GPT-OSS 20B', false),
    option('gpt-oss:120b', 'GPT-OSS 120B', false),
  ],
  ollama: [
    option('gemma4:e2b', 'Gemma 4 E2B', true),
    option('gemma4:e4b', 'Gemma 4 E4B', true),
    option('qwen4:35b-a3b', 'Qwen 4 35B A3B', true),
  ],
}

export function presetModels(provider: LlmProvider): ModelOption[] {
  const { fastModel, smartModel } = MODEL_DEFAULTS[provider]
  const models = new Map<string, ModelOption>([fastModel, smartModel].map(id => [id, { id, name: id }]))
  for (const preset of MODEL_PRESETS[provider]) models.set(preset.id, preset)
  return [...models.values()]
}

function stringList(value: unknown): string[] | undefined {
  return Array.isArray(value) ? value.filter((item) => typeof item === 'string') : undefined
}

let catalog: Promise<ModelOption[]> | undefined
let catalogExpiresAt = 0
/** Share the public catalog across dialog openings; no provider key is sent. */
function openRouterModels(refresh = false): Promise<ModelOption[]> {
  if (!refresh && catalog && Date.now() < catalogExpiresAt) return catalog
  const controller = new AbortController()
  const timeout = setTimeout(() => controller.abort(), 10_000)
  catalogExpiresAt = Date.now() + 5 * 60_000
  const pending = fetch('https://openrouter.ai/api/v1/models', {
    signal: controller.signal,
    credentials: 'omit',
    cache: refresh ? 'no-store' : 'default',
  })
    .then(async (response) => {
      if (!response.ok) throw new Error('Model catalog unavailable')
      const result: unknown = await response.json()
      const rows = result && typeof result === 'object' && 'data' in result ? result.data : null
      if (!Array.isArray(rows)) throw new Error('Invalid model catalog')
      const models = new Map<string, ModelOption>()
      for (const row of rows.slice(0, 5000)) {
        if (!row || typeof row !== 'object' || typeof row.id !== 'string' || !/^[A-Za-z0-9][A-Za-z0-9._:/@+-]{0,199}$/.test(row.id) || row.id.endsWith(':batch')) continue
        const inputs = stringList(row.architecture?.input_modalities)
        const outputs = stringList(row.architecture?.output_modalities)
        if ((inputs && !inputs.includes('text')) || (outputs && (outputs.length !== 1 || outputs[0] !== 'text'))) continue
        models.set(row.id, { id: row.id, name: typeof row.name === 'string' ? row.name.slice(0, 200) : row.id,
          architecture: { input_modalities: inputs, output_modalities: outputs },
          supported_parameters: stringList(row.supported_parameters) })
      }
      if (!models.size) throw new Error('Empty model catalog')
      return [...models.values()]
    }).catch((error: unknown) => {
      if (catalog === pending) {
        catalog = undefined
        catalogExpiresAt = 0
      }
      throw error
    })
    .finally(() => clearTimeout(timeout))
  catalog = pending
  return pending
}

export async function providerModels(provider: LlmProvider, key: string, signal: AbortSignal, refresh = false): Promise<ModelOption[]> {
  let models: ModelOption[]
  if (provider === 'openrouter') {
    models = await openRouterModels(refresh)
  } else {
    const headers: Record<string, string> = { 'X-LLM-Provider': provider }
    if (catalogNeedsKey(provider)) headers['X-LLM-Key'] = key
    const result = await apiJson<{ models: ModelOption[] }>('/api/llm/models', {
      headers, signal, skipHydrate: true, skipAuthCheck: true, cache: 'no-store',
    })
    models = result.models
  }
  const remaining = new Map(models.map(model => [model.id, model]))
  const preferred: ModelOption[] = []
  for (const preset of presetModels(provider)) {
    const model = remaining.get(preset.id)
    if (!model) continue
    remaining.delete(preset.id)
    preferred.push({
      ...model, name: model.name === model.id ? preset.name : model.name,
      architecture: {
        input_modalities: model.architecture?.input_modalities ?? preset.architecture?.input_modalities,
        output_modalities: model.architecture?.output_modalities ?? preset.architecture?.output_modalities,
      },
      supported_parameters: model.supported_parameters ?? preset.supported_parameters,
    })
  }
  return preferred.concat([...remaining.values()].sort((a, b) => a.name.localeCompare(b.name)))
}
