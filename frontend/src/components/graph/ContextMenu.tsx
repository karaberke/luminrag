import { useEffect, useRef, type ReactNode } from 'react'

export default function ContextMenu({ left, top, onClose, children }: {
  left: number
  top: number
  onClose: () => void
  children: ReactNode
}) {
  const menu = useRef<HTMLDivElement>(null)
  useEffect(() => {
    const trigger = document.activeElement
    const outside = (event: PointerEvent) => {
      if (event.target instanceof Node && !menu.current?.contains(event.target)) onClose()
    }
    menu.current?.querySelector('button')?.focus({ preventScroll: true })
    document.addEventListener('pointerdown', outside)
    return () => {
      document.removeEventListener('pointerdown', outside)
      if (trigger instanceof HTMLElement && trigger.isConnected && document.activeElement === document.body) {
        trigger.focus({ preventScroll: true })
      }
    }
  }, [onClose])
  return <div ref={menu} role="group" aria-label="Node actions" className="graph-actions"
    style={{ left: Math.max(4, left), top: Math.max(4, top) }}
    onKeyDown={(event) => { if (event.key === 'Escape') { event.stopPropagation(); onClose() } }}>
    {children}
  </div>
}
