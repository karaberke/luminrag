import { useState } from 'react'

export const readingSizes = [50, 75, 85, 100, 115, 130, 150]
const key = 'luminrag.journal.reading-size'

export function useReadingSize() {
  const [size, setSize] = useState(() => {
    try {
      const saved = Number(localStorage.getItem(key))
      return readingSizes.includes(saved) ? saved : 100
    } catch { return 100 }
  })
  const change = (value: number) => {
    if (!readingSizes.includes(value)) return
    setSize(value)
    try { localStorage.setItem(key, String(value)) } catch { /* Keep the session preference. */ }
  }
  return [size, change] as const
}
