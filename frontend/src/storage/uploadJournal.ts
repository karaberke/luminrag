import { bindOriginalsToJob, db, discardStagedOriginals, uploadJournalKey } from './db'
import type { LlmSettings } from '../utils/settings'

export type UploadPhase = 'uploading' | 'retrying' | 'paused' | 'offline' | 'finalizing' | 'error'

export interface UploadJournal {
  id: string
  workspaceId: string
  generation: number
  serverGeneration?: string
  originalsId: string
  files: { name: string; size: number; type: string; slides: boolean }[]
  offsets: number[]
  chunkBytes: number
  phase: UploadPhase
  message?: string
  committing: boolean
  needsProvider?: boolean
  provider: Omit<LlmSettings, 'key'> & { usedKey: boolean; connectionId?: string }
}

export const canTransfer = (j: UploadJournal) => j.phase !== 'paused' && j.phase !== 'error'

export async function readJournal(workspaceId: string): Promise<UploadJournal | undefined> {
  return (await db.settings.get(uploadJournalKey(workspaceId)))?.value as UploadJournal | undefined
}

/** User commands and server acknowledgements can arrive in different tabs. */
export async function changeJournal(workspaceId: string, id: string, update: (current: UploadJournal) => UploadJournal | undefined) {
  return db.transaction('rw', db.settings, db.workspaces, async () => {
    const current = await readJournal(workspaceId)
    if (current?.id !== id) return
    const ws = await db.workspaces.get(workspaceId)
    if (!ws || (ws.generation ?? 0) !== current.generation) return
    const next = update(current)
    if (next) await db.settings.put({ id: uploadJournalKey(workspaceId), value: next })
    return next
  })
}

export async function finishTransfer(transfer: UploadJournal, jobId: string) {
  return db.transaction('rw', db.settings, db.workspaces, async () => {
    if ((await readJournal(transfer.workspaceId))?.id !== transfer.id) return
    await bindOriginalsToJob(transfer.originalsId, jobId)
    await db.settings.delete(uploadJournalKey(transfer.workspaceId))
    return jobId
  })
}

export async function forgetTransfer(transfer: UploadJournal, allowUnresolved: boolean) {
  return db.transaction('rw', db.settings, async () => {
    const current = await readJournal(transfer.workspaceId)
    if (current?.id !== transfer.id) return false
    if (current.committing && current.phase !== 'error' && current.phase !== 'paused') {
      throw new Error('The server is confirming this upload. Wait for its job status.')
    }
    if (current.committing && !allowUnresolved) throw new Error('Check your materials, then confirm Forget upload to discard this recovery record.')
    await discardStagedOriginals(current.originalsId)
    await db.settings.delete(uploadJournalKey(transfer.workspaceId))
    return !current.committing
  })
}
