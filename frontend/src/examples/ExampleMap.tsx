import type { ExampleNotebook, ExampleQuestion } from './data'

interface Props {
  notebook: ExampleNotebook
  selected: ExampleQuestion
  excluded: ReadonlySet<string>
  onQuestion: (question: ExampleQuestion) => void
  onSource: (id: string) => void
}

function supports(question: ExampleQuestion, id: string) {
  return question.evidence.some(item => item.sourceId === id)
}

export function ExampleMap({ notebook, selected, excluded, onQuestion, onSource }: Props) {
  const { questions, sources } = notebook
  return <section className="sample-map" aria-label="Knowledge map">
    <div className="sample-map-labels"><h3>Topics</h3><h3>Sources</h3></div>
    <div className="sample-map-grid">
      <div className="sample-map-nodes">
        {questions.map(q => (
          <button key={q.id} aria-pressed={q === selected} onClick={() => onQuestion(q)}>
            {q.topic}
          </button>
        ))}
      </div>
      <svg aria-hidden="true" viewBox="0 0 100 100" preserveAspectRatio="none">
        {questions.map((q, i) => sources.map((source, j) => {
          if (!supports(q, source.id)) return null
          const y = (i + .5) * 100 / questions.length
          const end = (j + .5) * 100 / sources.length
          return <path key={q.id + source.id} d={`M0 ${y} C48 ${y} 52 ${end} 100 ${end}`}
            data-active={q === selected} data-excluded={excluded.has(source.id)} />
        }))}
      </svg>
      <div className="sample-map-nodes">
        {sources.map(source => (
          <button key={source.id} aria-haspopup="dialog" data-active={supports(selected, source.id)}
            data-excluded={excluded.has(source.id)} onClick={() => onSource(source.id)}>
            {source.kind}
            {excluded.has(source.id) && <span className="sr-only"> (excluded)</span>}
          </button>
        ))}
      </div>
    </div>
  </section>
}
