import { useLayoutEffect, type RefObject } from 'react'

export function useComposerPanel(
  open: boolean,
  triggerRef: RefObject<HTMLButtonElement | null>,
  panelRef: RefObject<HTMLDivElement | null>,
) {
  useLayoutEffect(() => {
    const panel = panelRef.current
    const anchor = triggerRef.current
    const form = anchor?.form
    if (!open || !panel || !anchor || !form) return
    const container = anchor.closest('.reading-feed, main')
    const viewport = window.visualViewport
    const place = () => {
      const bounds = container?.getBoundingClientRect()
      const top = Math.max(bounds?.top ?? 0, viewport?.offsetTop ?? 0)
      const bottom = Math.min(bounds?.bottom ?? window.innerHeight, (viewport?.offsetTop ?? 0) + (viewport?.height ?? window.innerHeight))
      const button = anchor.getBoundingClientRect()
      const composer = form.getBoundingClientRect()
      const above = button.top - top - 12
      const below = bottom - composer.bottom - 12
      const openAbove = below < panel.scrollHeight + 2 && above >= below
      panel.style.top = openAbove ? 'auto' : 'calc(100% + 6px)'
      panel.style.bottom = openAbove ? composer.bottom - button.top + 6 + 'px' : 'auto'
      panel.style.maxHeight = Math.max(0, openAbove ? above : below) + 'px'
    }
    place()
    const observer = typeof ResizeObserver === 'undefined' ? null : new ResizeObserver(place)
    observer?.observe(form)
    for (const child of panel.children) observer?.observe(child)
    container?.addEventListener('scroll', place)
    window.addEventListener('resize', place)
    viewport?.addEventListener('resize', place)
    return () => {
      observer?.disconnect()
      container?.removeEventListener('scroll', place)
      window.removeEventListener('resize', place)
      viewport?.removeEventListener('resize', place)
    }
  }, [open, triggerRef, panelRef])
}
