import type { Theme } from '../theme'

export function initialTheme(): Theme {
  try {
    return localStorage.getItem('lumin-theme') === 'dark' ? 'dark' : 'light'
  } catch { return 'light' }
}

const GRAPH_FALLBACKS: Record<string, string> = {
  topic: '#5a8065', subtopic: '#80866b', content: '#728a8d', note: '#a18768',
  'path-day': '#275f3f', 'path-night': '#badbc2', 'label-day': '#242c27', 'label-night': '#edf0ea',
  'edge-day': '#8e9991', 'edge-night': '#858f88', 'stage-day': '#f2f3ef', 'stage-night': '#222823',
  'backdrop-day': '#fbfaf7', 'backdrop-night': '#1c211e',
}

/** Canvas cannot resolve CSS custom properties itself, so resolve our shared tokens once. */
export function graphPalette(dark: boolean): Record<string, string> {
  const styles = typeof document === 'undefined' ? undefined : getComputedStyle(document.documentElement)
  const palette: Record<string, string> = {}
  for (const name of ['topic', 'subtopic', 'content', 'note', 'path', 'label', 'edge', 'stage', 'backdrop']) {
    const token = ['topic', 'subtopic', 'content', 'note'].includes(name) ? name : `${name}-${dark ? 'night' : 'day'}`
    palette[name] = styles?.getPropertyValue(`--lumin-graph-${token}`).trim() || GRAPH_FALLBACKS[token]
  }
  return palette
}
