export const meta = {
  name: 'prompt-iterate',
  description: 'Eval-driven prompt loop: spec -> frozen evals -> ideate -> run -> grade -> critique -> refine -> accept/reject',
  whenToUse: 'Improve a prompt or text artifact against measurable criteria without overfitting to the cases used to critique it',
  phases: [
    { title: 'Spec', detail: 'success criteria + rubric' },
    { title: 'Evals', detail: 'frozen cases, split dev / val / test' },
    { title: 'Ideate', detail: '3 independent drafts, scored on dev' },
    { title: 'Iterate', detail: 'run, grade, critique, refine, accept on val' },
    { title: 'Final', detail: 'one-shot test-set score' },
  ],
}

// args: {
//   goal:      string   what the prompt must make a model do (required)
//   artifact:  string?  existing prompt to improve (becomes candidate 0 and the test baseline)
//   criteria:  string[]? measurable success criteria (generated if absent)
//   nCases:    number?  total eval cases (default 24)
//   maxRounds: number?  hard cap on refine rounds (default 5)
//   margin:    number?  val-score gain needed to accept a revision (default 0.02)
// }
//
// Splits: dev (critique sees these), val (accept/reject gate), test (scored once at the end).
// val is reused every round, so it leaks slowly; test is the only unbiased number.

const goal = args?.goal
if (!goal) throw new Error('args.goal is required')
const maxRounds = args.maxRounds || 5
const nCases = args.nCases || 24
const margin = args.margin ?? 0.02
const WEAK = 0.85 // dev cases scoring below this feed the critique
const MAX_FAILURES = 6

const GRADER_LENSES = [
  'literal compliance: does the output follow every explicit instruction and format rule?',
  'goal alignment: would a user who wrote the goal be satisfied with this output?',
  'skeptic: look for subtle errors, hallucination, hedging or padding; default to a lower score when unsure',
]
const ANGLES = [
  'MINIMAL: shortest prompt that states role, task and output format; no examples',
  'EXAMPLE-HEAVY: few-shot, 3-4 worked examples that cover edge cases; brief rules',
  'CONSTRAINT-HEAVY: explicit rules, failure modes to avoid, and a strict output schema',
]
const REFINE_MODES = [
  'CONSERVATIVE: smallest edit that fixes the diagnosed causes',
  'BOLD: restructure if the diagnoses suggest a deeper flaw',
]

// ---------- schemas ----------
const STR = { type: 'string' }
const NUM = { type: 'number' }
const list = items => ({ type: 'array', items })
const obj = (properties, required = Object.keys(properties)) => ({ type: 'object', properties, required })

const SPEC_SCHEMA = obj({ criteria: list(STR), rubric: STR })
const CASES_SCHEMA = obj({ cases: list(obj({ id: STR, input: STR, expected: STR, kind: STR })) })
const DRAFT_SCHEMA = obj({ prompt: STR, changelog: STR }, ['prompt'])
const GRADE_SCHEMA = obj({ score: NUM, reason: STR })
const CRITIQUE_SCHEMA = obj({ diagnoses: list(obj({ caseId: STR, rootCause: STR, fix: STR })) })

// ---------- helpers ----------
const mean = xs => (xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : 0)
const round3 = x => Math.round(x * 1000) / 1000
const bullets = xs => `- ${xs.join('\n- ')}`
const clamp01 = x => Math.max(0, Math.min(1, x))

// ---------- scoring: execute -> grade, per case, no barrier between stages ----------
async function evaluate(prompt, cases, tag, rubric) {
  const rows = await pipeline(
    cases,
    c =>
      agent(
        `You are the model that receives the PROMPT below as its instructions. Respond to the INPUT exactly as the prompt directs. Return only your response.\n\nPROMPT:\n${prompt}\n\nINPUT:\n${c.input}`,
        { label: `run:${tag}:${c.id}`, phase: 'Iterate' },
      ),
    (output, c) =>
      parallel(
        GRADER_LENSES.map((lens, i) => () =>
          agent(
            `Grade one output on a 0.0-1.0 scale. Lens: ${lens}\n\nRUBRIC:\n${rubric}\n\nGOAL: ${goal}\nINPUT: ${c.input}\nEXPECTED BEHAVIOUR: ${c.expected}\nOUTPUT UNDER TEST:\n${output}\n\nYou see only the output, not how it was produced. Cite one concrete reason.`,
            { label: `grade${i}:${tag}:${c.id}`, phase: 'Iterate', schema: GRADE_SCHEMA },
          ),
        ),
      ).then(gs => {
        const valid = gs.filter(Boolean) // a failed grader is dropped, never counted as zero
        if (!valid.length) return null
        return {
          id: c.id,
          input: c.input,
          expected: c.expected,
          output,
          score: mean(valid.map(g => clamp01(g.score))),
          reasons: valid.map(g => g.reason),
        }
      }),
  )
  const ok = rows.filter(Boolean)
  if (ok.length < cases.length) log(`[${tag}] dropped ${cases.length - ok.length}/${cases.length} cases (agent/grader failure)`)
  return { rows: ok, score: mean(ok.map(r => r.score)) }
}

// ---------- 1. Spec ----------
phase('Spec')
const spec = await agent(
  `Goal for a prompt: ${goal}\n${args.criteria ? `Given criteria:\n${bullets(args.criteria)}\n` : ''}\nWrite 4-6 MEASURABLE success criteria (each checkable on a single output) and a 0.0-1.0 scoring rubric that says what 0.0, 0.5 and 1.0 look like. No vague criteria like "clear" or "good".`,
  { label: 'spec', phase: 'Spec', schema: SPEC_SCHEMA },
)
if (!spec) throw new Error('spec agent failed')
const criteria = args.criteria || spec.criteria
const rubric = `Criteria:\n${bullets(criteria)}\n\n${spec.rubric}`

// ---------- 2. Evals before drafts, then freeze ----------
phase('Evals')
const gen = await agent(
  `Goal for a prompt: ${goal}\nCriteria:\n${bullets(criteria)}\n\nWrite ${nCases} test cases (input + expected behaviour). Mix: ~50% typical, ~25% edge cases, ~25% adversarial or ambiguous. Do not write any prompt. Ids c01, c02, ... Each case's "kind" is typical | edge | adversarial.`,
  { label: 'evals', phase: 'Evals', schema: CASES_SCHEMA },
)
if (!gen || gen.cases.length < 12) throw new Error('need at least 12 eval cases')
const dev = gen.cases.filter((_, i) => i % 4 < 2)
const val = gen.cases.filter((_, i) => i % 4 === 2)
const test = gen.cases.filter((_, i) => i % 4 === 3)
log(`cases frozen: dev=${dev.length} val=${val.length} test=${test.length}`)

// ---------- 3. Ideate: independent drafts, scored on dev ----------
phase('Ideate')
const drafts = (
  await parallel(
    ANGLES.map((angle, i) => () =>
      agent(
        `Write a prompt that achieves this goal: ${goal}\nCriteria:\n${bullets(criteria)}\nStyle angle: ${angle}\nDo not see or imitate other drafts. Return the prompt text.`,
        { label: `draft${i}`, phase: 'Ideate', schema: DRAFT_SCHEMA },
      ),
    ),
  )
).filter(Boolean).map((d, i) => ({ name: `draft${i}`, prompt: d.prompt }))
if (args.artifact) drafts.unshift({ name: 'original', prompt: args.artifact })

const ranked = (
  await parallel(drafts.map(d => () => evaluate(d.prompt, dev, `dev-${d.name}`, rubric).then(r => ({ ...d, dev: r }))))
).filter(Boolean).sort((a, b) => b.dev.score - a.dev.score)
if (!ranked.length) throw new Error('no draft could be scored')
ranked.forEach(r => log(`ideate: ${r.name} dev=${round3(r.dev.score)}`))

let incumbent = { ...ranked[0], val: await evaluate(ranked[0].prompt, val, 'val-incumbent', rubric) }
const history = [{ round: 0, name: incumbent.name, dev: round3(incumbent.dev.score), val: round3(incumbent.val.score), accepted: true }]

// ---------- 4-8. Iterate ----------
phase('Iterate')
let dry = 0
for (let round = 1; round <= maxRounds && dry < 2; round++) {
  const failures = incumbent.dev.rows.filter(r => r.score < WEAK).sort((a, b) => a.score - b.score).slice(0, MAX_FAILURES)
  if (!failures.length) { log(`no dev failures below ${WEAK}; stopping`); break }

  const crit = await agent(
    `Diagnose why this prompt fails on specific cases. Every diagnosis must cite a caseId from the list; generic advice like "be clearer" is invalid.\n\nPROMPT:\n${incumbent.prompt}\n\nRUBRIC:\n${rubric}\n\nFAILURES:\n${JSON.stringify(
      failures.map(f => ({ caseId: f.id, input: f.input, expected: f.expected, output: f.output, score: round3(f.score), graderReasons: f.reasons })),
      null,
      1,
    )}`,
    { label: `critique:r${round}`, phase: 'Iterate', schema: CRITIQUE_SCHEMA },
  )
  if (!crit?.diagnoses.length) { dry++; log(`round ${round}: no usable critique`); continue }

  const revisions = (
    await parallel(
      REFINE_MODES.map((mode, i) => () =>
        agent(
          `Revise the prompt to fix the diagnoses without breaking what already works. Mode: ${mode}.\n\nPROMPT:\n${incumbent.prompt}\n\nDIAGNOSES:\n${JSON.stringify(crit.diagnoses, null, 1)}\n\nReturn the full revised prompt and a one-line changelog.`,
          { label: `refine${i}:r${round}`, phase: 'Iterate', schema: DRAFT_SCHEMA },
        ),
      ),
    )
  ).filter(Boolean)

  const [top] = (
    await parallel(revisions.map((rv, i) => () => evaluate(rv.prompt, dev, `dev-r${round}c${i}`, rubric).then(d => ({ ...rv, dev: d }))))
  ).filter(Boolean).sort((a, b) => b.dev.score - a.dev.score)
  if (!top) { dry++; continue }

  const topVal = await evaluate(top.prompt, val, `val-r${round}`, rubric)
  const accepted = topVal.score - incumbent.val.score > margin
  const prevById = Object.fromEntries(incumbent.val.rows.map(r => [r.id, r.score]))
  const regressed = topVal.rows.filter(r => prevById[r.id] != null && prevById[r.id] - r.score > 0.2).map(r => r.id)
  log(`round ${round}: dev ${round3(incumbent.dev.score)}->${round3(top.dev.score)} val ${round3(incumbent.val.score)}->${round3(topVal.score)} ${accepted ? 'ACCEPT' : 'REJECT'}${regressed.length ? ` | val regressions: ${regressed.join(',')}` : ''} | ${top.changelog || ''}`)
  history.push({ round, dev: round3(top.dev.score), val: round3(topVal.score), accepted, regressed, changelog: top.changelog || '' })

  if (accepted) incumbent = { name: `round${round}`, prompt: top.prompt, dev: top.dev, val: topVal }
  dry = accepted ? 0 : dry + 1
}

// ---------- Final: test set touched exactly once ----------
phase('Final')
const finalTest = await evaluate(incumbent.prompt, test, 'test-final', rubric)
const baseTest = args.artifact ? await evaluate(args.artifact, test, 'test-original', rubric) : null
log(`TEST (unseen): best=${round3(finalTest.score)}${baseTest ? ` original=${round3(baseTest.score)}` : ''}`)

return {
  bestPrompt: incumbent.prompt,
  bestName: incumbent.name,
  criteria,
  scores: {
    dev: round3(incumbent.dev.score),
    val: round3(incumbent.val.score),
    testBest: round3(finalTest.score),
    testOriginal: baseTest ? round3(baseTest.score) : null,
  },
  history,
  testFailures: finalTest.rows.filter(r => r.score < 0.7).map(r => ({ id: r.id, score: round3(r.score), reasons: r.reasons })),
}
