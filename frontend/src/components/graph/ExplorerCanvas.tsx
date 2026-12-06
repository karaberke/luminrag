import { useEffect, useMemo } from 'react'
import { SigmaContainer, useRegisterEvents, useSigma } from '@react-sigma/core'
import type { GraphData } from '../../types'
import { useTheme } from '../../theme'
import { fitGraphBounds } from '../../utils/graphViewport'
import { graphOptions } from './graphStyles'
import { toGraphology } from './toGraphology'
import '@react-sigma/core/lib/style.css'

interface Props {
  data: GraphData
  focusId?: string
  readingSize: number
  onSelect: (id: string) => void
}

function MapEvents({ onSelect }: Pick<Props, 'onSelect'>) {
  const sigma = useSigma()
  const register = useRegisterEvents()
  useEffect(() => {
    register({ clickNode: ({ node }) => onSelect(node) })
  }, [register, onSelect])
  useEffect(() => {
    const fit = () => {
      sigma.resize()
      fitGraphBounds(sigma, { animate: false })
    }
    const observer = new ResizeObserver(fit)
    observer.observe(sigma.getContainer())
    fit()
    return () => observer.disconnect()
  }, [sigma])
  return null
}

export default function ExplorerCanvas({ data, focusId, readingSize, onSelect }: Props) {
  const { theme } = useTheme()
  const options = useMemo(() => {
    const base = graphOptions(theme === 'dark', readingSize / 100)
    return { ...base, settings: { ...base.settings, enableNodeDrag: false, enableEdgeEvents: false,
      inertiaDuration: 0, zoomDuration: 0, doubleClickZoomingDuration: 0 } }
  }, [theme, readingSize])
  const graph = useMemo(() => {
    const renderGraph = toGraphology(data)
    const ring = data.nodes.filter(node => node.id !== focusId)
    ring.forEach((node, index) => {
      const angle = Math.PI / 2 - (2 * Math.PI * index / ring.length)
      renderGraph.mergeNodeAttributes(node.id, { x: Math.cos(angle), y: Math.sin(angle) })
    })
    if (focusId && renderGraph.hasNode(focusId)) {
      renderGraph.mergeNodeAttributes(focusId, { x: 0, y: 0, selected: true, size: 11 })
    }
    return renderGraph
  }, [data, focusId])

  return <SigmaContainer className="explorer-map" graph={graph} options={options}>
    <MapEvents onSelect={onSelect} />
  </SigmaContainer>
}
