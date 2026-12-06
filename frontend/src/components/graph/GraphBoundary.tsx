import { Component, type ReactNode } from 'react'

interface Props {
  children: ReactNode
  fallback: string
  onRetry?: () => void
}

export default class GraphBoundary extends Component<Props, { error: string | null }> {
  state = { error: null as string | null }

  static getDerivedStateFromError(error: unknown) {
    return { error: error instanceof Error ? error.message : 'Graph display failed' }
  }

  render() {
    if (this.state.error === null) return this.props.children
    return <div role="alert" className="p-4 text-sm">
      <p>{/WebGL|rendering context/i.test(this.state.error) ? 'The map needs WebGL 2.' : 'The map could not be displayed.'} {this.props.fallback}</p>
      <button type="button" className="mt-2 underline" onClick={() => {
        this.props.onRetry?.()
        this.setState({ error: null })
      }}>Retry map</button>
    </div>
  }
}
