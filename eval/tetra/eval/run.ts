// Offline evaluation: messy utterances against a map built from a live capture (eval/fixture.json,
// written by `orca plugin dev request . nav.inputs`). Decides only; navigates nothing.
//
//   node --experimental-strip-types eval/run.ts --model deepseek-v4-flash --variant nested \
//        [--extra '{"thinking":{"type":"disabled"}}'] [--url http://localhost:4000/v1] [--protocol openai-json]
//
// The API key comes from $LITELLM_MASTER_KEY, else the LITELLM_MASTER_KEY= line of $KEY_FILE.
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { decide, navigate, type DecisionConfig, type Outcome } from '../src/decide.ts'
import { buildMap, leaves, type NavMap, type Snapshot } from '../src/map.ts'
import type { Catalog } from '../src/catalog.ts'

type Expect = { cmd?: string; ws?: { project?: string; name?: string }; chat?: string; none?: boolean }
type Case = { said: string; expect: Expect }

const arg = (name: string, fallback = ''): string => {
  const i = process.argv.indexOf(`--${name}`)
  return i >= 0 ? process.argv[i + 1] : fallback
}

const fixture = JSON.parse(readFileSync(new URL('./fixture.json', import.meta.url), 'utf8')) as { snapshot: Snapshot; catalog: Catalog }
const cases = JSON.parse(readFileSync(new URL('./utterances.json', import.meta.url), 'utf8')) as Case[]

function expectedId(e: Expect): string | null {
  if (e.none) return null
  if (e.cmd) return `cmd:${e.cmd}`
  if (e.chat) {
    const c = fixture.snapshot.chats.find((x) => x.label.includes(e.chat!))
    if (!c) throw new Error(`no chat ${e.chat}`)
    return `chat:${c.sessionId}`
  }
  const hits = fixture.snapshot.workspaces.filter((w) => (!e.ws!.project || w.project === e.ws!.project) && (!e.ws!.name || w.name === e.ws!.name))
  if (hits.length !== 1) throw new Error(`${JSON.stringify(e.ws)} matches ${hits.length} workspaces`)
  return `ws:${hits[0].id}`
}

/** Every action straight under the root: one question, if it fits in 255 + "none". */
function flatten(map: NavMap): NavMap {
  const all = leaves(map)
  if (all.length > 255) throw new Error(`flat map needs ${all.length} options`)
  return { ...map, nodes: { ...map.nodes, root: { ...map.nodes.root, children: all } } }
}

function mapFor(variant: string): NavMap {
  if (variant === 'flat') return flatten(buildMap(fixture.snapshot, fixture.catalog, { now: 0 }))
  if (variant === 'nested16') return buildMap(fixture.snapshot, fixture.catalog, { maxOptions: 16, now: 0 })
  if (variant === 'nested52') return buildMap(fixture.snapshot, fixture.catalog, { maxOptions: 52, now: 0 })
  return buildMap(fixture.snapshot, fixture.catalog, { now: 0 })
}

const pct = (xs: number[], p: number): number => {
  if (!xs.length) return 0
  const s = [...xs].sort((a, b) => a - b)
  return s[Math.min(s.length - 1, Math.floor((p / 100) * s.length))]
}

async function main(): Promise<void> {
  const variant = arg('variant', 'nested')
  const key =
    process.env.LITELLM_MASTER_KEY ||
    (process.env.KEY_FILE ? readFileSync(process.env.KEY_FILE, 'utf8').split('\n').find((l) => l.startsWith('LITELLM_MASTER_KEY='))?.split('=').slice(1).join('=').trim().replace(/^["']|["']$/g, '') : undefined)
  const cfg: DecisionConfig = {
    protocol: (arg('protocol', 'openai-json') as DecisionConfig['protocol']),
    url: arg('url', 'http://localhost:4000/v1'),
    model: arg('model', 'deepseek-v4-flash'),
    apiKey: key,
    timeoutMs: 60000,
    extraBody: arg('extra') ? (JSON.parse(arg('extra')) as Record<string, unknown>) : undefined
  }
  const map = mapFor(variant)
  const rows: { said: string; expected: string | null; got: string | null; ok: boolean; outcome: Outcome }[] = []
  const queue = cases.map((c, i) => ({ c, i }))
  const concurrency = Number(arg('concurrency', '4'))
  const results: typeof rows = new Array(cases.length)
  await Promise.all(
    Array.from({ length: concurrency }, async () => {
      for (let job = queue.shift(); job; job = queue.shift()) {
        const expected = expectedId(job.c.expect)
        const outcome = await navigate(map, job.c.said, (req) => decide(cfg, req), cfg)
        const got = outcome.result === 'action' ? outcome.nodeId ?? null : null
        const ok = outcome.result !== 'error' && got === expected
        results[job.i] = { said: job.c.said, expected, got, ok, outcome }
      }
    })
  )
  rows.push(...results)
  const steps = rows.flatMap((r) => r.outcome.steps.map((s) => s.latencyMs))
  const totals = rows.map((r) => r.outcome.totalMs)
  const summary = {
    model: cfg.model,
    variant,
    extra: cfg.extraBody ?? null,
    cases: rows.length,
    correct: rows.filter((r) => r.ok).length,
    accuracy: rows.filter((r) => r.ok).length / rows.length,
    errors: rows.filter((r) => r.outcome.result === 'error').length,
    meanSteps: rows.reduce((a, r) => a + r.outcome.steps.length, 0) / rows.length,
    rootOptions: map.nodes.root.children!.length + 1,
    stepMs: { p50: Math.round(pct(steps, 50)), p90: Math.round(pct(steps, 90)), mean: Math.round(steps.reduce((a, b) => a + b, 0) / (steps.length || 1)) },
    utteranceMs: { p50: Math.round(pct(totals, 50)), p90: Math.round(pct(totals, 90)) }
  }
  mkdirSync(new URL('./results/', import.meta.url), { recursive: true })
  const tag = `${cfg.model.replace(/[^a-z0-9.-]/gi, '_')}-${variant}${arg('tag') ? `-${arg('tag')}` : ''}`
  const label = (id: string | null) => (id ? (map.nodes[id]?.label ?? id) : 'none')
  writeFileSync(
    new URL(`./results/${tag}.json`, import.meta.url),
    JSON.stringify(
      {
        summary,
        rows: rows.map((r) => ({
          said: r.said,
          expected: label(r.expected),
          got: label(r.got),
          ok: r.ok,
          result: r.outcome.result,
          error: r.outcome.error,
          path: r.outcome.steps.map((s) => `${s.chosenId} (${s.options} opts, ${Math.round(s.latencyMs)} ms)`)
        }))
      },
      null,
      1
    )
  )
  console.log(JSON.stringify(summary))
  for (const r of rows) if (!r.ok) console.log(`  MISS "${r.said}": expected ${label(r.expected)}, got ${label(r.got)}${r.outcome.error ? ` (${r.outcome.error})` : ''}`)
}

void main()
