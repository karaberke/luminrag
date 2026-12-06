import { useEffect, useMemo, useRef, useState } from 'react'
import { SigmaContainer, useRegisterEvents, useSigma } from '@react-sigma/core'
import { UndirectedGraph } from 'graphology'
import { pathLine } from 'sigma/rendering'
import type { SigmaEventPayload, SigmaNodeEventPayload } from 'sigma/types'
import { useTheme } from '../../theme'
import { browseMapSettings, graphOptions } from './graphStyles'
import type { TopicMapData } from './TopicOverview'
import TopicBranchLayer from './TopicBranchLayer'
import { TopicBranches } from './topicBranches'
import type { TopicExpansion, TopicNode } from './topicExpansion'
import '@react-sigma/core/lib/style.css'

interface Props {
  data: TopicMapData
  expansion: TopicExpansion
  readingSize: number
  onSelect: (node: TopicNode) => void
}

function MapControls({ onSelect, layer }: Pick<Props, 'onSelect'> & { layer: TopicBranches }) {
  const sigma = useSigma()
  const register = useRegisterEvents()
  const lastRoot = useRef<string | null>(null)
  useEffect(() => {
    const graph = sigma.getGraph()
    const highlight = (node: string, enabled: boolean) => {
      sigma.setNodesState([node, ...graph.neighbors(node)], { isHighlighted: enabled })
      sigma.setEdgesState(graph.edges(node), { isHighlighted: enabled })
    }
    const onBranch = ({ event }: SigmaEventPayload) =>
      event.original.target instanceof Element && !!event.original.target.closest('.topic-branch-node')
    const pick = (payload: SigmaNodeEventPayload) => {
      if (onBranch(payload)) return
      lastRoot.current = payload.node
      highlight(payload.node, false)
      onSelect({ id: payload.node, name: graph.getNodeAttribute(payload.node, 'name'), node_type: 'topic' })
    }
    register({
      enterNode: ({ node }) => highlight(node, true),
      leaveNode: ({ node }) => highlight(node, false),
      clickNode: pick,
      doubleClickNode: payload => {
        payload.preventSigmaDefault()
        // Sigma counts rapid clicks across distinct nodes as a double-click.
        if (lastRoot.current !== payload.node) pick(payload)
      },
      doubleClickStage: payload => { if (onBranch(payload)) payload.preventSigmaDefault() },
    })
  }, [sigma, register, onSelect])

  return <div className="topic-map-controls" role="group" aria-label="Map controls">
    <button type="button" aria-label="Zoom out" title="Zoom out" onClick={() => void sigma.getCamera().zoomOut({ duration: 0 })}>−</button>
    <button type="button" aria-label="Zoom in" title="Zoom in" onClick={() => void sigma.getCamera().zoomIn({ duration: 0 })}>+</button>
    <button type="button" aria-label="Fit map" onClick={() => layer.fit(sigma)}>Fit</button>
  </div>
}

export default function TopicMap({ data, expansion, readingSize, onSelect }: Props) {
  const { theme } = useTheme()
  const seed = useMemo(() => {
    const positions = new Float32Array(data.nodes.length * 2)
    const goldenAngle = Math.PI * (3 - Math.sqrt(5))
    for (let i = 0; i < data.nodes.length; i++) {
      positions[2 * i] = Math.sqrt(i) * Math.cos(i * goldenAngle)
      positions[2 * i + 1] = Math.sqrt(i) * Math.sin(i * goldenAngle)
    }
    return positions
  }, [data])
  const [layout, setLayout] = useState<Float32Array | null>(null)
  const needsLayout = data.nodes.length > 1 && data.edges.length > 0 && typeof Worker !== 'undefined'
  useEffect(() => {
    if (!needsLayout) return
    let worker: Worker | undefined
    let cancelled = false
    const request = new Promise<Float32Array>((resolve, reject) => {
      worker = new Worker(new URL('./topicMapLayout.worker.ts', import.meta.url), { type: 'module' })
      worker.onmessage = (event: MessageEvent<Float32Array>) => resolve(event.data)
      worker.onerror = reject
      const positions = seed.slice()
      const edges = new Uint32Array(data.edges.length * 2)
      for (let i = 0; i < data.edges.length; i++) {
        edges[2 * i] = data.edges[i][0]
        edges[2 * i + 1] = data.edges[i][1]
      }
      worker.postMessage({ positions, edges }, [positions.buffer, edges.buffer])
    })
    request.catch(() => seed).then(positions => {
      worker?.terminate()
      if (!cancelled) setLayout(positions)
    })
    return () => { cancelled = true; worker?.terminate() }
  }, [data, seed, needsLayout])
  const positions = needsLayout ? layout : seed
  const map = useMemo(() => {
    if (!positions) return null
    const model = new UndirectedGraph()
    data.nodes.forEach(({ id, name }, i) => model.addNode(id, {
      name, label: name, node_type: 'topic', x: positions[i * 2], y: positions[i * 2 + 1],
    }))
    const lineWidth = data.edges.length > 2 * model.order ? .7 : 1.2
    for (const [a, b] of data.edges) model.addEdge(data.nodes[a].id, data.nodes[b].id, { relation: 'RELATED_TO', size: lineWidth })
    const baseRadius = Math.max(1.2, Math.min(6, 28 / Math.sqrt(model.order)))
    model.updateEachNodeAttributes((id, attrs) => ({
      ...attrs, size: baseRadius * (1 + Math.min(2, Math.log2(1 + model.degree(id)) / 3)),
    }), { attributes: ['size'] })
    return { graph: model, layer: new TopicBranches() }
  }, [data, positions])
  const options = useMemo(() => {
    const base = graphOptions(theme === 'dark', readingSize / 100)
    // Every edge pays for the most complex registered path, even when drawn straight.
    const hasLoops = data.edges.some(([source, target]) => source === target)
    return {
      ...base,
      primitives: hasLoops ? undefined : { edges: { paths: [pathLine()] } },
      settings: {
        ...base.settings, ...browseMapSettings, nodeLabelEvents: false as const,
        hideEdgesOnMove: data.edges.length >= 10_000, hideLabelsOnMove: data.nodes.length >= 2000,
        labelGridCellSize: Math.max(75, Math.round(110 * readingSize / 100)), labelDensity: .8,
        labelRenderedSizeThreshold: data.nodes.length <= 12 || data.edges.length === 0 ? 0 : Math.max(4, 5 * readingSize / 100),
        zoomToSizeRatioFunction: Math.sqrt,
      },
    }
  }, [theme, readingSize, data])
  if (!map) return <p className="topic-map-loading" role="status">Arranging topics…</p>
  return <SigmaContainer className="topic-map" graph={map.graph} options={options}>
    <TopicBranchLayer layer={map.layer} expansion={expansion} readingSize={readingSize} onSelect={onSelect} />
    <MapControls onSelect={onSelect} layer={map.layer} />
  </SigmaContainer>
}
