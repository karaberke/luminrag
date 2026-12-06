import type { ReflectionVerdict } from '../types'

export default function ReflectionBadge({ verdict }: { verdict: ReflectionVerdict }) {
  // Earlier Fast-mode backups included scores even when the review was skipped.
  const skipped = verdict.verification_status === 'skipped' || /fast mode:\s*reflection skipped/i.test(verdict.reasoning)
  const unavailable = verdict.verification_status === 'unavailable' || /reflection unavailable/i.test(verdict.reasoning)

  if (skipped || unavailable) {
    const explanation = unavailable
      ? 'AI verification was unavailable. Check the cited passages before relying on this answer.'
      : verdict.reasoning && !/fast mode:/i.test(verdict.reasoning)
        ? verdict.reasoning
        : 'Fast mode skipped verification. Check the cited passages or use Thorough mode for an AI review.'
    return <details className="answer-verification"><summary>{unavailable ? 'Verification unavailable' : 'Verification skipped'}</summary><p>{explanation}</p></details>
  }

  const flags = [
    { label: 'Relevant', value: verdict.is_relevant },
    { label: 'Supported', value: verdict.is_supported },
    { label: 'Useful', value: verdict.is_useful },
  ]

  return (
    <details className="answer-verification">
      <summary>Answer review</summary>
      <ul>{flags.map(({ label, value }) => <li key={label}><span aria-hidden="true">{value ? '✓' : '×'}</span> {label}<span className="sr-only">{value ? ', yes' : ', no'}</span></li>)}</ul>
      <p>{verdict.reasoning}</p>
    </details>
  )
}
