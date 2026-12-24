import { createContext, useContext, type ComponentProps } from 'react'
import ReactMarkdown, { type Components, type Options } from 'react-markdown'
import remarkMath from 'remark-math'
import rehypeKatex from 'rehype-katex'
import { markdownLiterals } from '../utils/citations'
import { trustedMarkdownImageUrl } from '../utils/source'

export interface RichTextProps {
  text: string
  className?: string
  citations?: { indices: ReadonlySet<number>; open: (index: number) => void }
}

// LLMs frequently emit custom operator names that are not KaTeX built-ins.
// Replace them with \operatorname{...} before parsing so KaTeX can render them.
const MATH_ALIASES: [RegExp, string][] = [
  [/\\softmax\b/g,  '\\operatorname{softmax}'],
  [/\\sigmoid\b/g,  '\\operatorname{sigmoid}'],
  [/\\relu\b/g,     '\\operatorname{ReLU}'],
  [/\\ReLU\b/g,     '\\operatorname{ReLU}'],
  [/\\argmax\b/g,   '\\operatorname{arg\\,max}'],
  [/\\argmin\b/g,   '\\operatorname{arg\\,min}'],
  [/\\diag\b/g,     '\\operatorname{diag}'],
  [/\\tr\b/g,       '\\operatorname{tr}'],
  [/\\prox\b/g,     '\\operatorname{prox}'],
  [/\\conv\b/g,     '\\operatorname{conv}'],
  [/\\norm\b/g,     '\\operatorname{norm}'],
]

function sanitizeMath(text: string): string {
  let out = text

  // LLMs often emit [ \latex ] without backslashes on the brackets.
  // Allow optional leading/trailing whitespace and flexible spacing around brackets.
  // Requires content to start with \ so markdown [text](url) links are never affected.
  out = out.replace(/^[ \t]*\[\s+(\\[^\n]+?)\s+\][ \t]*$/gm, '\\[ $1 \\]')

  // remark-math expects dollars. Leave code examples and existing formulas alone.
  if (out.includes('\\(') || out.includes('\\[')) {
    out = out.replace(markdownLiterals, literal => {
      if (literal.startsWith('\\(')) return '$' + literal.slice(2, -2) + '$'
      if (literal.startsWith('\\[')) return '\n\n$$\n' + literal.slice(2, -2).trim() + '\n$$\n\n'
      return literal
    })
  }

  for (const [pattern, replacement] of MATH_ALIASES) {
    out = out.replace(pattern, replacement)
  }
  return out
}

const CitationsContext = createContext<RichTextProps['citations']>(undefined)

function MarkdownLink({ href, children, title }: ComponentProps<'a'>) {
  const citations = useContext(CitationsContext)
  const match = href?.match(/^#citation-(\d+)$/)
  if (!match || !citations) {
    return <a href={href} target="_blank" rel="noreferrer" title={title}>{children}</a>
  }

  const number = Number(match[1])
  const index = number - 1
  if (!citations.indices.has(index)) return <>{children}</>
  return (
    <button
      type="button"
      onClick={event => {
        event.currentTarget.focus({ preventScroll: true })
        citations.open(index)
      }}
      title={`Jump to source [${number}]`}
      aria-label={`Open source ${number} citation details`}
      aria-haspopup="dialog"
      className="reader-citation"
    >
      [{number}]
    </button>
  )
}

const MARKDOWN_COMPONENTS: Components = {
  img: ({ src, alt }) => {
    const trusted = trustedMarkdownImageUrl(typeof src === 'string' ? src : undefined)
    return trusted ? <img src={trusted} alt={alt ?? ''} loading="lazy" /> : <span>{alt ?? ''}</span>
  },
  a: MarkdownLink,
}

const REMARK_PLUGINS = [remarkMath]
const REHYPE_PLUGINS: Options['rehypePlugins'] = [
  [rehypeKatex, { throwOnError: false, strict: false }],
]

// Labels sit inside buttons and headings. Keep KaTeX's MathML and visual
// spans, but never insert links, images or Markdown blocks into a control.
const LABEL_EXCLUSIONS = ['a', 'img', 'p', 'pre', 'blockquote', 'ul', 'ol', 'li', 'hr', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6']

export function MathLabel({ text }: { text: string }) {
  return <ReactMarkdown remarkPlugins={REMARK_PLUGINS} rehypePlugins={REHYPE_PLUGINS}
    disallowedElements={LABEL_EXCLUSIONS} unwrapDisallowed>
    {sanitizeMath(text)}
  </ReactMarkdown>
}

export function RichText({ text, className, citations }: RichTextProps) {
  if (!text) return null
  return (
    <CitationsContext.Provider value={citations}>
      <div className={className}>
        <ReactMarkdown
          remarkPlugins={REMARK_PLUGINS}
          rehypePlugins={REHYPE_PLUGINS}
          components={MARKDOWN_COMPONENTS}
        >
          {sanitizeMath(text)}
        </ReactMarkdown>
      </div>
    </CitationsContext.Provider>
  )
}
