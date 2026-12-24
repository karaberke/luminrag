import { Component, Suspense, type ReactNode } from 'react'

interface Props {
  children: ReactNode
  loading: ReactNode
  fallback?: ReactNode
}

// Suspense covers pending imports. A rejected import stays rejected until reload.
export default class LazyView extends Component<Props> {
  state = { failed: false }

  static getDerivedStateFromError() {
    return { failed: true }
  }

  render() {
    const { children, loading, fallback = loading } = this.props
    if (this.state.failed) return fallback
    return <Suspense fallback={loading}>{children}</Suspense>
  }
}
