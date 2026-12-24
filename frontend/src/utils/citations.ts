import type { Message } from '../types'

const markerPattern = /(?<!\w|\\|\[)\[([0-9]{1,4}(?:[ \t]*,[ \t]*[0-9]{1,4}){0,31})\](?![\](]|\[(?!\d))/g
const vectorPrefix = /(?:\b(?:vector|array|tuple|coordinates|query code|latent code)(?:\s+(?:is|was))?|=)\s*$/i

// Skip fenced examples, balanced code spans and the formula delimiters used in lecture answers.
const fencedCode = /^ {0,3}(?<fence>`{3,}|~{3,})(?![`~])[^\n]*\n[\s\S]*?(?:^ {0,3}\k<fence>[`~]*[ \t]*$|(?![\s\S]))/
const inlineCode = /(?<![\\`])(?<ticks>`+)(?!`)[\s\S]*?(?<!`)\k<ticks>(?!`)/
const math = /(?<!\\)\$\$[^$]*\$\$|(?<!\\)\$(?:\\.|[^$\\\n])+\$|\\\((?:[^\\]|\\(?![()]))*\\\)|\\\[(?:[^\\]|\\(?![[\]]))*\\\]/
export const markdownLiterals = new RegExp([fencedCode, inlineCode, math].map(pattern => pattern.source).join('|'), 'gm')
// A quotation may contain the paper's own numbered bibliography references.
// Keep these delimiters in sync with _QUOTATION in backend/utils/context.py.
const quotation = /"[^"\n]{4,512}"|“[^”\n]{4,512}”|(?<![\p{L}\p{N}_])'[^'\n]{4,512}'(?![\p{L}\p{N}_])|‘[^’\n]{4,512}’/u
const citationLiterals = new RegExp([markdownLiterals.source, quotation.source].join('|'), 'gmu')

/** Older saved answers contain only numbered references and their ordered evidence. */
export function answerCitations({ content, evidence = [], cited_chunk_ids }: Pick<Message, 'content' | 'evidence' | 'cited_chunk_ids'>) {
  const allowed = cited_chunk_ids === undefined ? undefined : new Set(cited_chunk_ids)
  const indices = new Set<number>()
  if (!evidence.length || !content.includes('[')) return { text: content, indices }

  const literals = content.matchAll(citationLiterals)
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

function wordPart(char: string): boolean {
  return /[\p{L}\p{N}\p{M}_]/u.test(char) && !/[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}\p{Script=Hangul}]/u.test(char)
}

// Match the backend's quote boundaries when displaying previously saved evidence.
export function cutsToken(text: string | string[], index: number): boolean {
  if (index <= 0 || index >= text.length) return false
  // PDF matches use UTF-16 offsets. Saved excerpts use arrays of Unicode code points.
  const [left, before = ''] = Array.from(text.slice(Math.max(0, index - 4), index)).reverse()
  const [right, after = ''] = Array.from(text.slice(index, index + 4))
  const digit = /\p{Nd}/u
  if (wordPart(left) && wordPart(right)) return true
  if ('-‐‑'.includes(left) && wordPart(before) && wordPart(right)) return true
  if ('-‐‑'.includes(right) && wordPart(left) && wordPart(after)) return true
  if ('+-−'.includes(left) && (digit.test(right) || right === '.' && digit.test(after))) return true
  return ('.,'.includes(left) && digit.test(right) && (left === '.' || digit.test(before)))
    || (digit.test(left) && '.,'.includes(right) && digit.test(after))
}
