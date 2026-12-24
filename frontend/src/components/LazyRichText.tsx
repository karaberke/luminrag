import { lazy } from 'react'
import LazyView from './LazyView'
import type { RichTextProps } from './RichText'

// Download the markdown/math renderer only when there is content to display.
const Renderer = lazy(() => import('./RichText').then(({ RichText }) => ({ default: RichText })))
const LabelRenderer = lazy(() => import('./RichText').then(({ MathLabel }) => ({ default: MathLabel })))

export function MathLabel({ text }: { text: string }) {
  if (!text.includes('$') && !text.includes('\\(') && !text.includes('\\[')) return text
  return <LazyView loading={text}><LabelRenderer text={text} /></LazyView>
}

export default function LazyRichText(props: RichTextProps) {
  return (
    <LazyView loading={<div className={props.className}>{props.text}</div>}>
      <Renderer {...props} />
    </LazyView>
  )
}
