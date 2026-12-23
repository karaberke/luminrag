import { useLayoutEffect, useRef, type ReactNode } from 'react'

interface Props {
  labelledBy: string
  children: ReactNode
  onClose?: () => void
  className?: string
  alert?: boolean
  fullscreen?: boolean
}

export default function Modal({ labelledBy, children, onClose, className = '', alert, fullscreen }: Props) {
  const dialogRef = useRef<HTMLDialogElement>(null)
  useLayoutEffect(() => {
    const dialog = dialogRef.current
    if (!dialog) return
    const trigger = document.activeElement
    dialog.showModal()
    return () => {
      dialog.close()
      if (trigger instanceof HTMLElement && trigger.isConnected) trigger.focus({ preventScroll: true })
    }
  }, [])
  return <dialog ref={dialogRef} className={fullscreen ? className : `workspace-dialog ${className}`}
    aria-labelledby={labelledBy} aria-modal="true" role={alert ? 'alertdialog' : undefined}
    onCancel={event => { event.preventDefault(); event.stopPropagation(); onClose?.() }}>
    {children}
  </dialog>
}
