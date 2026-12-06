import type { Message } from '../types'

/** Older saved answers contain only numbered references and their ordered evidence. */
export function answerCitations({ content, evidence = [], cited_chunk_ids }: Pick<Message, 'content' | 'evidence' | 'cited_chunk_ids'>) {
  const allowed = cited_chunk_ids === undefined ? undefined : new Set(cited_chunk_ids)
  const indices = new Set<number>()
  const text = content.replace(/\[(\d+)\](?!\(|\[)/g, (marker, digits: string) => {
    const number = Number(digits)
    const index = number - 1
    const passage = evidence[index]
    if (!passage || (allowed && !allowed.has(passage.id))) return marker
    indices.add(index)
    return `[${number}](#citation-${number})`
  })
  return { text, indices }
}
