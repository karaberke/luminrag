import type { Message } from '../types'

export interface ExampleSource {
  id: string
  title: string
  kind: string
  credit: string
  url: string
  passages: readonly string[]
}

export interface ExampleQuestion {
  id: string
  topic: string
  question: string
  answer: string
  /** Each [n] in the answer points to evidence[n - 1]. Passage indices start at zero. */
  evidence: readonly { sourceId: string; passageIndex: number }[]
}

export interface ExampleConnection {
  from: string
  to: string
  label: string
}

export interface ExampleNotebook {
  id: string
  title: string
  subject: string
  description: string
  sources: readonly ExampleSource[]
  questions: readonly ExampleQuestion[]
  connections: readonly ExampleConnection[]
}

/** Use the regular citation renderer without opening a workspace or reading its source cache. */
export function exampleAnswer(notebook: ExampleNotebook, question: ExampleQuestion): Required<Pick<Message, 'content' | 'evidence'>> {
  return {
    content: question.answer,
    evidence: question.evidence.map(({ sourceId, passageIndex }) => {
      const source = notebook.sources.find(item => item.id === sourceId)
      const text = source?.passages[passageIndex]
      if (!source || !text) throw new Error(`Missing passage for ${notebook.id}/${question.id}`)
      return {
        id: `${notebook.id}:${source.id}:${passageIndex}`,
        source: source.id,
        title: source.title,
        section_title: `Passage ${passageIndex + 1}`,
        modality: 'document',
        text,
      }
    }),
  }
}

export const examples: readonly ExampleNotebook[] = [
  {
    id: 'transformers',
    title: 'Inside a Transformer',
    subject: 'Machine learning',
    description: 'Follow the path from a word in a sentence to a patch of pixels in a photograph.',
    sources: [
      {
        id: 'attention', title: 'Attention Is All You Need', kind: 'Transformer',
        credit: 'Vaswani et al. · 2017', url: 'https://arxiv.org/abs/1706.03762',
        passages: [
          'Section 3.2 describes how each position forms a query. Comparing it with the keys at other positions produces weights. The output combines the corresponding values using those weights.',
          'In section 3.1, the original encoder and decoder each contain six layers. During generation, a mask keeps a decoder position from looking ahead at later output tokens.',
          'Section 3.5 adds a position signal to each input embedding. This gives the model information about token order even though it processes the sequence in parallel.',
        ],
      },
      {
        id: 'bert', title: 'BERT and language understanding', kind: 'BERT',
        credit: 'Devlin et al. · 2018', url: 'https://arxiv.org/abs/1810.04805',
        passages: [
          'Section 3 describes an encoder that builds a representation for each word piece using context from both directions. It does not need to generate the sentence from left to right.',
          'In section 3.1, the researchers select 15% of the WordPiece tokens for prediction. Within that group they replace 80% with a mask and 10% with a random token. The remaining 10% keep their original value.',
          'Section 3 introduces a special first token, [CLS]. The model can use its final representation to classify the whole input sequence.',
        ],
      },
      {
        id: 'vit', title: 'An Image is Worth 16x16 Words', kind: 'Vision Transformer',
        credit: 'Dosovitskiy et al. · 2020', url: 'https://arxiv.org/abs/2010.11929',
        passages: [
          'In section 3.1, the team divides an image into equal squares, flattens each patch into a vector and projects it to the width of the Transformer. A patch now occupies one position in a sequence.',
          'The model adds learned position embeddings and places a trainable classification token before the patch sequence. The final state of that token feeds the image classifier (section 3.1).',
        ],
      },
    ],
    questions: [
      {
        id: 'context', topic: 'Self-attention', question: 'How does a word pick up meaning from its neighbors?',
        answer: 'Think of “bank” in “the river flooded its bank.” **Self-attention** lets the model weigh other words, such as “river,” when it builds a representation of “bank” [1]. In BERT, a clue can come from either side of the word [2].',
        evidence: [{ sourceId: 'attention', passageIndex: 0 }, { sourceId: 'bert', passageIndex: 0 }],
      },
      {
        id: 'mask', topic: 'Masked words', question: 'Does BERT hide every token it picks for prediction?',
        answer: 'The 15% refers to **tokens selected for prediction**. Of those, 80% become a mask, 10% become a random token and 10% stay unchanged [1]. So about 12 of every 100 input tokens become literal masks.',
        evidence: [{ sourceId: 'bert', passageIndex: 1 }],
      },
      {
        id: 'order', topic: 'Token order', question: 'Why can BERT look ahead when a decoder cannot?',
        answer: 'The original Transformer has six encoder layers and six decoder layers. Its decoder generates an output one step at a time, so it masks future output positions [1]. BERT learns from text that is already present, which lets its encoder use both sides of a missing word [2].',
        evidence: [{ sourceId: 'attention', passageIndex: 1 }, { sourceId: 'bert', passageIndex: 0 }],
      },
      {
        id: 'image', topic: 'Image patches', question: 'How many tokens does a 224 × 224 image produce?',
        answer: 'With 16 × 16 patches, each side fits 14 patches. That gives **196 patch tokens** [1]. ViT adds one classification token, bringing the sequence to **197** [2]. The extra token plays a similar role to BERT’s [CLS] token [3].',
        evidence: [{ sourceId: 'vit', passageIndex: 0 }, { sourceId: 'vit', passageIndex: 1 }, { sourceId: 'bert', passageIndex: 2 }],
      },
    ],
    connections: [
      { from: 'attention', to: 'bert', label: 'Encoder context' },
      { from: 'bert', to: 'vit', label: 'Classification tokens' },
      { from: 'vit', to: 'attention', label: 'Position embeddings' },
    ],
  },
  {
    id: 'psychology',
    title: 'What makes a memory stick?',
    subject: 'Psychology',
    description: 'Compare rereading, recalling and spacing practice across three studies of memory.',
    sources: [
      {
        id: 'prose', title: 'Test-enhanced learning', kind: 'Prose recall',
        credit: 'Roediger & Karpicke · 2006', url: 'https://pubmed.ncbi.nlm.nih.gov/16507066/',
        passages: [
          'Students studied short texts. Some reread them while others wrote down what they remembered without feedback. The researchers measured recall after five minutes, two days or one week.',
          'Rereading gave students an advantage on the five-minute test. Students who had practiced recall remembered more after two days and after a week. Rereading also made students feel more confident.',
        ],
      },
      {
        id: 'words', title: 'The critical importance of retrieval for learning', kind: 'Vocabulary',
        credit: 'Karpicke & Roediger · 2008', url: 'https://pubmed.ncbi.nlm.nih.gov/18276894/',
        passages: [
          'After students correctly recalled a foreign vocabulary item, the experiment varied whether they would study it again, retrieve it again, do both or stop practicing it.',
          'Continuing to retrieve a word after the first correct answer improved delayed recall. Extra study alone brought no measurable improvement in this experiment. Students’ predictions did not track their later scores.',
        ],
      },
      {
        id: 'spacing', title: 'Spacing effects in learning', kind: 'Review timing',
        credit: 'Cepeda et al. · 2008', url: 'https://pubmed.ncbi.nlm.nih.gov/19076480/',
        passages: [
          'Over 1,350 participants learned facts and reviewed them after a gap of up to three and a half months. The researchers then waited up to a year before testing memory.',
          'For a given test date, recall initially improved as the study gap grew, then declined. A longer wait until the test generally favored a longer gap between study sessions.',
        ],
      },
    ],
    questions: [
      {
        id: 'recall', topic: 'Recall or reread', question: 'Which worked better a week later, rereading or a practice test?',
        answer: 'Students who **practiced recalling the text** remembered more after a week [1]. They had written what they remembered without feedback [2]. The timing matters. On a test just five minutes later, rereading had the advantage [1].',
        evidence: [{ sourceId: 'prose', passageIndex: 1 }, { sourceId: 'prose', passageIndex: 0 }],
      },
      {
        id: 'confidence', topic: 'Confidence', question: 'Can feeling prepared mislead us?',
        answer: 'Yes. Rereading raised confidence even though the recall group performed better on delayed tests [1]. In a separate vocabulary experiment, students’ forecasts did not track their scores [2]. Neither result tells us how accurate any one student’s prediction will be.',
        evidence: [{ sourceId: 'prose', passageIndex: 1 }, { sourceId: 'words', passageIndex: 1 }],
      },
      {
        id: 'practice', topic: 'Practice tests', question: 'Should a flashcard disappear after the first correct answer?',
        answer: 'The researchers tested exactly that choice with foreign vocabulary [1]. Students who **kept retrieving** a word after getting it right remembered it better later. Simply seeing it again did not give the same benefit [2].',
        evidence: [{ sourceId: 'words', passageIndex: 0 }, { sourceId: 'words', passageIndex: 1 }],
      },
      {
        id: 'timing', topic: 'Study intervals', question: 'Is there a single best gap between study sessions?',
        answer: 'The best gap depended on **when memory was tested**. Longer delays generally favored wider spacing, but waiting too long also reduced recall [1]. The study followed people learning facts for up to a year [2]. The vocabulary study addressed what to practice, a different question from when to practice [3].',
        evidence: [{ sourceId: 'spacing', passageIndex: 1 }, { sourceId: 'spacing', passageIndex: 0 }, { sourceId: 'words', passageIndex: 0 }],
      },
    ],
    connections: [
      { from: 'prose', to: 'words', label: 'Retrieval practice' },
      { from: 'words', to: 'spacing', label: 'Review sessions' },
      { from: 'spacing', to: 'prose', label: 'Delayed tests' },
    ],
  },
  {
    id: 'astrophysics',
    title: 'When stars collide',
    subject: 'Astrophysics',
    description: 'Trace a collision from a ripple in spacetime to a flash of light in a distant galaxy.',
    sources: [
      {
        id: 'black-holes', title: 'The first black hole merger signal', kind: 'GW150914',
        credit: 'LIGO & Virgo · 2016', url: 'https://arxiv.org/abs/1602.03837',
        passages: [
          'On September 14, 2015, both LIGO detectors recorded a signal whose frequency rose from 35 to 250 hertz. Its shape matched the predicted final orbits, merger and settling of two black holes.',
          'The team estimated the original black holes at about 36 and 29 solar masses. The remnant measured about 62 solar masses. Gravitational waves carried away energy equivalent to roughly three solar masses.',
        ],
      },
      {
        id: 'neutron-stars', title: 'A binary neutron star inspiral', kind: 'GW170817',
        credit: 'LIGO & Virgo · 2017', url: 'https://arxiv.org/abs/1710.05832',
        passages: [
          'On August 17, 2017, LIGO and Virgo observed a second kind of collision. The inferred masses of the two objects, between 0.86 and 2.26 solar masses each, fit the range expected for neutron stars.',
          'The gravitational-wave data put the source about 40 megaparsecs away. A short gamma-ray burst detected just after the merger helped connect neutron star collisions with these bursts.',
        ],
      },
      {
        id: 'light', title: 'Following the merger across the spectrum', kind: 'Light signals',
        credit: 'Abbott et al. · 2017', url: 'https://arxiv.org/abs/1710.05833',
        passages: [
          'Fermi detected a burst of gamma rays about 1.7 seconds after the merger. Within 11 hours, the Swope telescope found a new point of visible light in the galaxy NGC 4993, also about 40 megaparsecs away.',
          'The ultraviolet glow faded within two days. Over roughly ten days, the light shifted toward redder wavelengths. Observers detected X-rays after about nine days and radio waves after about sixteen days.',
        ],
      },
    ],
    questions: [
      {
        id: 'signal', topic: 'The first chirp', question: 'What did the first gravitational-wave signal reveal?',
        answer: 'The frequency climbed from **35 to 250 hertz** as the black holes spiraled together. Both LIGO instruments saw the rising signal, often called a chirp [1]. The two objects left behind one black hole of about 62 solar masses [2].',
        evidence: [{ sourceId: 'black-holes', passageIndex: 0 }, { sourceId: 'black-holes', passageIndex: 1 }],
      },
      {
        id: 'masses', topic: 'Stellar masses', question: 'How could astronomers tell the two mergers apart?',
        answer: 'The 2015 pair weighed about 36 and 29 times the Sun’s mass [1]. For the 2017 pair, each object fell between 0.86 and 2.26 solar masses, consistent with neutron stars [2]. The gamma-ray burst strengthened that interpretation [3].',
        evidence: [{ sourceId: 'black-holes', passageIndex: 1 }, { sourceId: 'neutron-stars', passageIndex: 0 }, { sourceId: 'neutron-stars', passageIndex: 1 }],
      },
      {
        id: 'timing', topic: 'A burst of light', question: 'How long after the merger did Fermi see gamma rays?',
        answer: 'About **1.7 seconds**. The 2017 gravitational-wave signal gave astronomers a merger time [1]. Fermi independently recorded a short gamma-ray burst just afterward [2]. That close timing linked two different ways of observing the same event [3].',
        evidence: [{ sourceId: 'neutron-stars', passageIndex: 0 }, { sourceId: 'light', passageIndex: 0 }, { sourceId: 'neutron-stars', passageIndex: 1 }],
      },
      {
        id: 'afterglow', topic: 'Afterglow', question: 'What did telescopes see in the following days?',
        answer: 'Within 11 hours, observers found a new point of light in **NGC 4993** [1]. The ultraviolet glow faded within two days. X-rays appeared around day nine, and radio emission around day sixteen [2]. These are detection times, so they do not establish exactly when each signal began.',
        evidence: [{ sourceId: 'light', passageIndex: 0 }, { sourceId: 'light', passageIndex: 1 }],
      },
    ],
    connections: [
      { from: 'black-holes', to: 'neutron-stars', label: 'Merger masses' },
      { from: 'neutron-stars', to: 'light', label: 'A shared event' },
      { from: 'light', to: 'black-holes', label: 'Detection methods' },
    ],
  },
]
