import type { Message } from '../types'

const markerPattern = /(?<!\w|\\|\[)\[([0-9]{1,4}(?:[ \t]*,[ \t]*[0-9]{1,4}){0,31})\](?![\](]|\[(?!\d))/g
const vectorPrefix = /(?:\b(?:vector|array|tuple|coordinates|query code|latent code)(?:\s+(?:is|was))?|=)\s*$/i

// Skip fenced examples, balanced code spans and the formula delimiters used in lecture answers.
const fencedCode = /^ {0,3}(?<fence>`{3,}|~{3,})(?![`~])[^\n]*\n[\s\S]*?(?:^ {0,3}\k<fence>[`~]*[ \t]*$|(?![\s\S]))/
const inlineCode = /(?<![\\`])(?<ticks>`+)(?!`)[\s\S]*?(?<!`)\k<ticks>(?!`)/
const math = /(?<!\\)\$\$[^$]*\$\$|(?<!\\)\$(?:\\.|[^$\\\n])+\$|\\\((?:[^\\]|\\(?![()]))*\\\)|\\\[(?:[^\\]|\\(?![[\]]))*\\\]/
export const markdownLiterals = new RegExp([fencedCode, inlineCode, math].map(pattern => pattern.source).join('|'), 'gm')

/** Older saved answers contain only numbered references and their ordered evidence. */
export function answerCitations({ content, evidence = [], cited_chunk_ids }: Pick<Message, 'content' | 'evidence' | 'cited_chunk_ids'>) {
  const allowed = cited_chunk_ids === undefined ? undefined : new Set(cited_chunk_ids)
  const indices = new Set<number>()
  if (!evidence.length || !content.includes('[')) return { text: content, indices }

  const literals = content.matchAll(markdownLiterals)
  let literal = literals.next().value
  let adjacentMarkerEnd = -1
  const text = content.replace(markerPattern, (marker, numbers: string, offset: number) => {
    while (literal && literal.index + literal[0].length <= offset) literal = literals.next().value
    if (literal && literal.index <= offset) return marker
    if (content[offset - 1] === ']' && offset !== adjacentMarkerEnd) return marker
    if (numbers.includes(',') && vectorPrefix.test(content.slice(Math.max(0, offset - 48), offset))) return marker
    const parts = numbers.split(',').map(Number)
    if (parts.some(number => !evidence[number - 1] || (number >= 1900 && number <= 2100))) return marker
    adjacentMarkerEnd = offset + marker.length
    if (allowed && !parts.some(number => allowed.has(evidence[number - 1].id))) return marker
    return parts.map(number => {
      const index = number - 1
      if (allowed && !allowed.has(evidence[index].id)) return `[${number}]`
      indices.add(index)
      return `[${number}](#citation-${number})`
    }).join(' ')
  })
  return { text, indices }
}
