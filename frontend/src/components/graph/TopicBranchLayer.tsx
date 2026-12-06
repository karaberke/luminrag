import { useLayoutEffect, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import { useSigma } from '@react-sigma/core'
import { projection, type TopicBranches } from './topicBranches'
import { compactGraphLabel } from './graphStyles'
import { branchLabels } from './topicBranchLabels'
import type { TopicExpansion, TopicNode } from './topicExpansion'
import './topicBranches.css'

interface Props {
  layer: TopicBranches
  expansion: TopicExpansion
  readingSize: number
  onSelect: (node: TopicNode) => void
}

export default function TopicBranchLayer({ layer, expansion, readingSize, onSelect }: Props) {
  const sigma = useSigma()
  const world = useRef<SVGGElement>(null)
  const press = useRef<{ x: number; y: number } | null>(null)
  const [scene, setScene] = useState(layer.scene)

  useLayoutEffect(() => {
    let wasHidden = false
    const resize = () => {
      const container = sigma.getContainer()
      if (!container.offsetWidth || !container.offsetHeight) {
        wasHidden = true
        return
      }
      sigma.resize(wasHidden)
      if (wasHidden) sigma.refresh({ partialGraph: {} })
      wasHidden = false
      layer.initializeViewport(sigma)
      setScene(layer.sync(sigma, expansion))
    }
    const observer = new ResizeObserver(resize)
    observer.observe(sigma.getContainer())
    resize()
    return () => observer.disconnect()
  }, [sigma, layer, expansion])

  useLayoutEffect(() => {
    if (!scene.nodes.size || !world.current) return
    const labels = branchLabels(sigma, scene, world.current, 12 * readingSize / 100)
    const update = () => {
      if (!world.current) return
      const { x, y, scale } = projection(sigma)
      // Pan/zoom moves the entire overlay with one transform. Labels and pointer
      // targets keep their screen size without a React render for each node.
      world.current.setAttribute('transform', `matrix(${scale} 0 0 ${-scale} ${x} ${y})`)
      world.current.style.setProperty('--branch-glyph-transform', `scale(${1 / scale}, ${-1 / scale})`)
      world.current.style.setProperty('--root-glyph-scale', String(sigma.scaleSize(1)))
      labels({ x, y, scale })
    }
    sigma.on('afterRender', update)
    update()
    return () => { sigma.off('afterRender', update) }
  }, [sigma, scene, readingSize])

  if (!scene.nodes.size) return null
  // The mouse layer stays in the event path for wheel, drag and touch gestures.
  return createPortal(<svg className="topic-branch-layer" role="group" aria-label="Expanded topic branches"
    fontSize={12 * readingSize / 100} onPointerDown={event => {
      press.current = event.isPrimary && event.button === 0 ? { x: event.clientX, y: event.clientY } : null
    }} onPointerMove={event => {
      const start = press.current
      if (start && Math.hypot(event.clientX - start.x, event.clientY - start.y) >= 8) press.current = null
    }} onPointerCancel={() => { press.current = null }}>
    <g ref={world}>
      {Array.from(scene.edges.values(), edge => {
        const from = scene.nodes.get(edge.source)!, to = scene.nodes.get(edge.target)!
        return <line key={edge.id} data-edge-id={edge.id} data-source={edge.source} data-target={edge.target} data-relation={edge.relation}
          x1={from.x} y1={from.y} x2={to.x} y2={to.y} vectorEffect="non-scaling-stroke" />
      })}
      {Array.from(scene.nodes.values(), node => {
        const expanded = scene.parents.has(node.id)
        const root = node.node_type === 'topic'
        return <g key={node.id} transform={`translate(${node.x} ${node.y})`}>
          <g className="topic-branch-node" data-node-id={node.id} data-node-type={node.node_type}
            role="button" aria-label={node.name} aria-expanded={root || node.node_type === 'subtopic' ? expanded : undefined}
            tabIndex={0}
            onKeyDown={event => {
              if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); onSelect(node) }
            }}
            onPointerUp={event => {
              const start = press.current
              press.current = null
              if (start && Math.hypot(event.clientX - start.x, event.clientY - start.y) < 8) onSelect(node)
            }}
            onClick={event => { if (!event.detail) onSelect(node) }}>
            <circle className="topic-branch-hit" r={13} />
            <g className={root ? 'topic-branch-root' : undefined}>
              {expanded && <circle className="topic-branch-ring" r={node.radius + 3} />}
              <circle className="topic-branch-dot" r={node.radius} />
            </g>
            <text y={node.radius + 8} dominantBaseline="hanging" textAnchor="middle">
              {compactGraphLabel(node.name)}
            </text>
            <title>{node.name}</title>
          </g>
        </g>
      })}
    </g>
  </svg>, sigma.getMouseLayer())
}
