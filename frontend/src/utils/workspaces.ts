import { zipSync, strFromU8, strToU8 } from 'fflate'
import { readBoundedArchive, type ArchiveLimits } from './archive'
import { activeWorkspaceId, cacheAsset, cachePassages, confirmWorkspaceSelection, createWorkspace, db, hasPendingOriginals, initializeStorage, selectionNeedsRestore, selectWorkspace, withOriginalsLock, workspaceGeneration } from '../storage/db'
import { readJournal } from '../storage/uploadJournal'
import { ApiError, apiJson, apiRequest, registerHydrator } from './api'

const hydration = new Map<string, Promise<void>>()
const saves = new Map<string, ReturnType<typeof setTimeout>>()
const saveQueues = new Map<string, Promise<void>>()
const MAX_BUNDLE_BYTES = 200 * 1024 * 1024
const MAX_EXPANDED_BYTES = 500 * 1024 * 1024
const BUNDLE_ARCHIVE_LIMITS: ArchiveLimits = {
  maxArchiveBytes: MAX_BUNDLE_BYTES, maxExpandedBytes: MAX_EXPANDED_BYTES,
  maxEntryBytes: MAX_BUNDLE_BYTES, maxEntries: 21_001, // Backend entries + 1,000 browser originals + browser metadata.
  limitMessage: 'The expanded backup is too large.', pathMessage: 'The backup contains an unsafe path.',
}
const MIME_TYPES: Record<string, string> = { png: 'image/png', jpg: 'image/jpeg', jpeg: 'image/jpeg', webp: 'image/webp', pdf: 'application/pdf', txt: 'text/plain' }

function unpackBundle(blob: Blob): Promise<Record<string, Uint8Array>> {
  if (blob.size > MAX_BUNDLE_BYTES) throw new Error('The backup is larger than 200 MB.')
  return blob.arrayBuffer().then((buffer) => readBoundedArchive(new Uint8Array(buffer), BUNDLE_ARCHIVE_LIMITS))
}

/** A clear in any tab or a selection change invalidates outstanding work on this copy. */
async function watchWorkspace(id: string) {
  const generation = workspaceGeneration(id)
  const record = await db.workspaces.get(id)
  if (!record) throw new Error('This knowledge base is no longer available on this device.')
  const assertCurrent = async () => {
    const current = await db.workspaces.get(id)
    if (!current || workspaceGeneration(id) !== generation || (current.generation ?? 0) !== (record.generation ?? 0)) {
      throw new Error('The knowledge base changed during this operation. Please try again.')
    }
    return current
  }
  return { record, generation, assertCurrent }
}

export async function loadBundleAssets(blob: Blob, workspaceId = activeWorkspaceId()): Promise<void> {
  const workspace = await watchWorkspace(workspaceId)
  const entries = await unpackBundle(blob)
  await workspace.assertCurrent()
  cacheBundleAssets(entries, workspaceId)
}
function cacheBundleAssets(entries: Record<string, Uint8Array>, workspaceId: string): void {
  if (workspaceId !== activeWorkspaceId()) return
  cachePassages(entries['chunks.jsonl'] ? strFromU8(entries['chunks.jsonl']) : '')
  for (const [path, bytes] of Object.entries(entries)) {
    if (!path.startsWith('assets/')) continue
    const type = MIME_TYPES[path.split('.').pop()?.toLowerCase() ?? ''] ?? 'application/octet-stream'
    const asset = new Blob([new Uint8Array(bytes)], { type })
    cacheAsset(path, asset)
    cacheAsset(path.replace('assets/', 'static/'), asset)
  }
  window.dispatchEvent(new Event('lumin-assets-updated'))
}

interface LocalRevision {
  workspace_id: string | null
  version: number
}

export async function hydrateWorkspace(id: string, previous?: LocalRevision): Promise<void> {
  const workspace = await watchWorkspace(id)
  const { record, generation } = workspace
  const key = JSON.stringify([id, generation, record.generation ?? 0, previous])
  const existing = hydration.get(key)
  if (existing) return existing
  const promise = (async () => {
    const form = new FormData()
    if (record.bundle) form.append('file', record.bundle, 'workspace.lumin')
    else form.append('empty', 'true')
    if (previous) {
      if (previous.workspace_id) form.append('previous_workspace_id', previous.workspace_id)
      form.append('previous_version', String(previous.version))
    }
    const status = await apiJson<{ version: number }>('/api/workspace/import', { method: 'POST', body: form, workspaceId: id, skipHydrate: true })
    const entries = record.bundle && id === activeWorkspaceId() ? await unpackBundle(record.bundle) : undefined
    await db.transaction('rw', db.workspaces, async () => {
      const current = await workspace.assertCurrent()
      if (current.version !== record.version || current.updatedAt !== record.updatedAt) {
        throw new Error('The saved browser copy changed while it was being restored. Please try again.')
      }
      if (Number.isSafeInteger(status.version) && status.version >= 0) await db.workspaces.update(id, { version: status.version })
    })
    if (entries && workspaceGeneration(id) === generation) cacheBundleAssets(entries, id)
  })().finally(() => hydration.delete(key))
  hydration.set(key, promise)
  return promise
}
registerHydrator(hydrateWorkspace)

// Self-hosted selections share one persistent server workspace. Finish an earlier import
// before touching that server on behalf of the next selected knowledge base.
let localRestore: Promise<unknown> = Promise.resolve()

export async function restoreSelectedWorkspace(previousWorkspace: string | null, hosted: boolean): Promise<string> {
  await initializeStorage()
  const id = activeWorkspaceId()
  const workspace = await watchWorkspace(id)
  const restore = async () => {
    await workspace.assertCurrent()
    const status = await apiJson<{ loaded?: unknown; workspace_id?: string | null; version: number }>('/api/workspace/status', { skipHydrate: true, workspaceId: id })
    const current = await workspace.assertCurrent()
    if (typeof status?.loaded !== 'boolean') throw new Error('The server returned an invalid workspace status.')
    const switchedLocalWorkspace = !hosted && (selectionNeedsRestore(id) || (previousWorkspace !== null && previousWorkspace !== id))
    const owner = hosted ? undefined : status.workspace_id
    if (owner && owner !== id && !switchedLocalWorkspace) {
      // A fresh browser, or a tab reconnecting, follows the authoritative self-hosted workspace.
      await db.transaction('rw', db.workspaces, async () => {
        if (!await db.workspaces.get(owner)) {
          await db.workspaces.add({ id: owner, name: 'Server knowledge base', version: 0, updatedAt: Date.now() })
        }
      })
      await workspace.assertCurrent()
      await selectWorkspace(owner)
      return owner
    }
    if (!status.loaded || (switchedLocalWorkspace && owner !== id)) {
      if (owner && owner !== id) {
        const outgoing = await db.workspaces.get(owner)
        if (!outgoing?.bundle || outgoing.version !== status.version) {
          throw new Error('Open the active server knowledge base and save its latest changes before switching.')
        }
      }
      await hydrateWorkspace(id, owner === undefined ? undefined : { workspace_id: owner, version: status.version })
      await workspace.assertCurrent()
      await saveWorkspaceBundle(id)
    } else if (!hosted) {
      // A self-hosted restart keeps the authoritative materials and resets the server revision.
      await saveWorkspaceBundle(id, { resetFromVersion: current.version })
    } else if (current.bundle) {
      await loadBundleAssets(current.bundle, id)
    } else {
      await saveWorkspaceBundle(id)
    }
    await workspace.assertCurrent()
    confirmWorkspaceSelection(id)
    return id
  }
  if (hosted) return restore()
  const operation = localRestore.then(restore, restore)
  localRestore = operation
  return operation
}

export function saveWorkspaceBundle(id = activeWorkspaceId(), options?: { resetFromVersion: number }): Promise<void> {
  const generation = workspaceGeneration(id)
  const previous = (saveQueues.get(id) ?? Promise.resolve()).catch(() => {})
  const operation = Promise.all([previous, db.workspaces.get(id)]).then(([, record]) => {
    if (record) return writeWorkspaceSnapshot(id, generation, record.generation ?? 0, options?.resetFromVersion)
  }).finally(() => {
    if (saveQueues.get(id) === operation) saveQueues.delete(id)
  })
  saveQueues.set(id, operation)
  return operation
}

async function writeWorkspaceSnapshot(id: string, generation: number, durableGeneration: number, resetFromVersion?: number): Promise<void> {
  // A self-hosted server has one local workspace; never export it into an inactive browser workspace.
  if (id !== activeWorkspaceId() || generation !== workspaceGeneration(id)) return
  const response = await apiRequest('/api/workspace/export', { workspaceId: id, skipHydrate: true, cache: 'no-store' })
  const bundle = await response.blob()
  const entries = await unpackBundle(bundle)
  if (!entries['manifest.json'] || !entries['graph.json']) throw new Error('The server returned an invalid knowledge base backup.')
  const manifest = JSON.parse(strFromU8(entries['manifest.json']))
  const header = response.headers.get('X-Workspace-Version')
  let version = header !== null ? Number(header) : Number(manifest.workspace_version)
  if (!Number.isSafeInteger(version) || version < 0) version = (await apiJson<{ version: number }>('/api/workspace/status', { workspaceId: id, skipHydrate: true })).version
  if (!Number.isSafeInteger(version) || version < 0) throw new Error('The server returned an invalid backup version.')
  const written = await db.transaction('rw', db.workspaces, async () => {
    const previous = await db.workspaces.get(id)
    if (!previous || id !== activeWorkspaceId() || generation !== workspaceGeneration(id) || (previous.generation ?? 0) !== durableGeneration) return false
    // Only the self-hosted loaded-state restore supplies a reset baseline. If
    // another snapshot changed it meanwhile, retain the normal stale guard.
    if (previous.version > version && previous.version !== resetFromVersion) return false
    await db.workspaces.update(id, { bundle, version, updatedAt: Date.now() })
    return true
  })
  if (!written || generation !== workspaceGeneration(id)) return
  cacheBundleAssets(entries, id)
  window.dispatchEvent(new Event('lumin-workspaces-updated'))
}

const isPlainObject = (value: unknown): value is Record<string, unknown> => typeof value === 'object' && value !== null && Object.getPrototypeOf(value) === Object.prototype

/**
 * Save before an explicit switch. If the server evicted this workspace's
 * temporary cache, leaving it is still safe when its browser backup is intact:
 * verify that backup read-only and never import, hydrate or rewrite it here.
 */
export async function prepareWorkspaceSwitch(id = activeWorkspaceId()): Promise<void> {
  const workspace = await watchWorkspace(id)
  try {
    await saveWorkspaceBundle(id)
    await workspace.assertCurrent()
    return
  } catch (error) {
    if (!(error instanceof ApiError) || !error.workspaceNotLoaded) throw error
    const status = await apiJson<{ loaded?: unknown }>('/api/workspace/status', { workspaceId: id, skipHydrate: true, cache: 'no-store' })
    if (!isPlainObject(status) || status.loaded !== false) throw error
  }
  const invalid = new Error('The saved browser copy could not be verified. Switching was stopped to protect your saved data.')
  const record = await workspace.assertCurrent()
  if (!record.bundle) throw invalid
  let manifest: unknown, graph: unknown
  try {
    const entries = await unpackBundle(record.bundle)
    if (!entries['manifest.json'] || !entries['chunks.jsonl'] || !entries['graph.json']) throw invalid
    manifest = JSON.parse(strFromU8(entries['manifest.json']))
    graph = JSON.parse(strFromU8(entries['graph.json']))
  } catch { throw invalid }
  // Missing format fields match the backend's legacy defaults.
  if (!isPlainObject(manifest) || (manifest.format !== undefined && manifest.format !== 'lumin') || (manifest.version !== undefined && manifest.version !== 1)) throw invalid
  if (!isPlainObject(graph) || !Array.isArray(graph.nodes) || !Array.isArray(graph.edges === undefined ? graph.links : graph.edges)) throw invalid
  const latest = await workspace.assertCurrent()
  if (!latest?.bundle || latest.bundle.size !== record.bundle.size || latest.version !== record.version || latest.updatedAt !== record.updatedAt) throw invalid
}

type WorkspaceDestination = { id: string } | { name: string } | { file: File }
let switching = false

export async function switchWorkspace(destination: WorkspaceDestination): Promise<void> {
  if (switching) throw new Error('A knowledge base switch is already in progress.')
  const previous = activeWorkspaceId()
  switching = true
  window.dispatchEvent(new Event('lumin-workspace-changing'))
  try {
    // A selection awaiting activation has accepted no edits. A self-hosted server may
    // still hold the preceding course, so its export cannot be used as this one's backup.
    if (!selectionNeedsRestore(previous)) {
      try {
        await prepareWorkspaceSwitch(previous)
      } catch (error) {
        if (!(error instanceof ApiError) || error.code !== 'workspace_inactive' || !('id' in destination)) throw error
        const status = await apiJson<{ workspace_id?: string }>('/api/workspace/status', { workspaceId: previous, skipHydrate: true })
        if (status.workspace_id !== destination.id) throw error
      }
    }
    if ('file' in destination) await selectImportedWorkspace(destination.file)
    else {
      const id = 'id' in destination ? destination.id : (await createWorkspace(destination.name)).id
      await selectWorkspace(id, true)
    }
  } finally {
    switching = false
    if (activeWorkspaceId() === previous) window.dispatchEvent(new Event('lumin-workspace-transition-ended'))
  }
}

export function scheduleWorkspaceSave(id = activeWorkspaceId()): void {
  if (id !== activeWorkspaceId()) return
  const generation = workspaceGeneration(id)
  clearTimeout(saves.get(id))
  saves.set(id, setTimeout(() => {
    saves.delete(id)
    if (generation !== workspaceGeneration(id) || selectionNeedsRestore(id)) return
    saveWorkspaceBundle(id).catch((error) => window.dispatchEvent(new CustomEvent('lumin-storage-error', { detail: error instanceof Error ? error.message : 'Could not save this knowledge base to your browser.' })))
  }, 700))
}

export async function exportWorkspace(): Promise<void> {
  const id = activeWorkspaceId()
  return withOriginalsLock(id, () => exportCommittedWorkspace(id))
}

async function exportCommittedWorkspace(id: string): Promise<void> {
  if (await hasPendingOriginals(id)) {
    const action = await readJournal(id)
      ? 'Use the upload controls to resume or cancel a paused transfer.'
      : 'If the upload was interrupted before processing started, open Add materials and select its files again.'
    throw new Error(`Wait for this knowledge base's upload to finish before exporting. ${action}`)
  }
  await saveWorkspaceBundle(id)
  const record = await db.workspaces.get(id)
  if (!record?.bundle) throw new Error('There is no saved knowledge base to export.')
  const entries = await unpackBundle(record.bundle)
  delete entries['quizzes.json']
  const originals = await db.rawFiles.where('workspaceId').equals(id).toArray()
  const expandedBytes = Object.values(entries).reduce((sum, bytes) => sum + bytes.byteLength, 0) + originals.reduce((sum, original) => sum + original.blob.size, 0)
  if (expandedBytes > MAX_EXPANDED_BYTES) throw new Error('This knowledge base exceeds the 500 MB backup limit. Split the materials into smaller knowledge bases before exporting.')
  const originalManifest: Array<{ path: string; name: string; source: string; type: string }> = []
  for (let index = 0; index < originals.length; index++) {
    const original = originals[index]
    const path = `originals/${index}`
    entries[path] = new Uint8Array(await original.blob.arrayBuffer())
    originalManifest.push({ path, name: original.name, source: original.source, type: original.blob.type })
  }
  entries['browser.json'] = strToU8(JSON.stringify({ name: record.name, originals: originalManifest,
    chats: (await db.chats.get(id))?.messages ?? [] }))
  const archive = zipSync(entries)
  if (Object.values(entries).reduce((sum, bytes) => sum + bytes.byteLength, 0) > MAX_EXPANDED_BYTES || archive.byteLength > MAX_BUNDLE_BYTES) throw new Error('This backup exceeds the 200 MB archive limit. Split the materials into smaller knowledge bases before exporting.')
  const url = URL.createObjectURL(new Blob([new Uint8Array(archive)], { type: 'application/zip' }))
  const link = document.createElement('a')
  link.href = url
  link.download = `${record.name.replace(/[^a-zA-Z0-9_-]/g, '_')}.lumin`
  link.click()
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}

async function selectImportedWorkspace(file: File): Promise<void> {
  const entries = await unpackBundle(file)
  if (!entries['manifest.json'] || !entries['graph.json']) throw new Error('This file is not a LuminRAG backup.')
  const { browserMetadataSchema } = await import('./validation')
  const browser = browserMetadataSchema.parse(entries['browser.json'] ? JSON.parse(strFromU8(entries['browser.json'])) : { name: file.name.replace(/\.lumin$/i, '').slice(0, 100) || 'Imported knowledge base' })
  // Commit the complete browser copy together before changing selection or server contents.
  const computeEntries = Object.fromEntries(Object.entries(entries).filter(([path]) => path !== 'browser.json' && path !== 'quizzes.json' && !path.startsWith('originals/')))
  const bundle = new Blob([new Uint8Array(zipSync(computeEntries))], { type: 'application/zip' })
  const id = await db.transaction('rw', db.workspaces, db.rawFiles, db.chats, async () => {
    const record = await createWorkspace(browser.name)
    await db.workspaces.update(record.id, { bundle })
    for (const original of browser.originals ?? []) {
      if (!entries[original.path]) continue
      await db.rawFiles.put({ id: `${record.id}:${original.name}`, workspaceId: record.id, name: original.name,
        source: original.source, blob: new Blob([new Uint8Array(entries[original.path])], { type: original.type || 'application/octet-stream' }) })
    }
    if (browser.chats) await db.chats.put({ workspaceId: record.id, messages: browser.chats })
    return record.id
  })
  try {
    await selectWorkspace(id, true)
  } catch (error) {
    await db.transaction('rw', db.workspaces, db.rawFiles, db.chats, async () => {
      await db.workspaces.delete(id)
      await db.rawFiles.where('workspaceId').equals(id).delete()
      await db.chats.delete(id)
    })
    throw error
  }
}
