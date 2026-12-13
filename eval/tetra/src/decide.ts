// The decision model interface, shaped after Jev's (as Oumi's write-up describes it): one `state`,
// one or more `choice` questions whose `criteria` map an option key to a description, and an
// answer that names one key, ideally with a probability per key. Keys are `o0`..`o255`: a
// dedicated model reads them as one reserved token each (<opt_0>..<opt_255>), one forward pass, no
// decoding. Two transports:
//   - 'jev':         POST {url}/decide with the request below; for a real decision server.
//   - 'openai-json': a chat model behind an OpenAI-compatible API (LiteLLM), forced to answer
//                    with a JSON schema whose `choice` is an enum of the keys. The stand-in.
import { CONTROL_BACK, CONTROL_NONE, type NavMap, type NavNode } from './map.ts'

export type DecisionRequest = {
  model: string
  state: string
  questions: Record<string, { type: 'choice'; instructions: string; criteria: Record<string, string> }>
}
export type DecisionAnswer = { choice: string; probabilities?: Record<string, number>; confidence?: number }
export type DecisionResponse = { answers: Record<string, DecisionAnswer>; latencyMs: number; raw?: unknown }

export type DecisionConfig = {
  protocol: 'openai-json' | 'jev'
  /** Base URL: http://localhost:4000/v1 (LiteLLM) or http://gx10-224c:8094/v1 (a JEV-style server). */
  url: string
  model: string
  apiKey?: string
  timeoutMs?: number
  /** Extra fields merged into the OpenAI body (e.g. to turn reasoning off). */
  extraBody?: Record<string, unknown>
}

export type Option = { key: string; id: string; text: string }

export const INSTRUCTIONS =
  'The person said what is in <said>, by voice: expect ums, false starts and misheard words. ' +
  'Pick the one option that best moves the Orca app toward what they asked for. A menu option ' +
  'opens a narrower list: pick it when what they want is among the things it contains. ' +
  'Names may be misheard (\"snow storm\" for snowstorm, \"onyx\" for onnx). ' +
  'Pick "None of these" only when they are not asking to go anywhere in Orca, or nothing here or inside a menu is related.'

/** The options for one menu: its children, then the controls. Keys follow position. */
export function optionsFor(map: NavMap, menuId: string, depth: number): Option[] {
  const menu = map.nodes[menuId]
  const ids = [...(menu?.children ?? []).filter((id) => map.nodes[id])]
  if (depth > 0) ids.push(CONTROL_BACK)
  ids.push(CONTROL_NONE)
  return ids.map((id, i) => ({ key: `o${i}`, id, text: describe(map.nodes[id], id, map) }))
}

/** What a menu holds, as words the model can match: its leaves' labels, cut to a budget. */
export function preview(map: NavMap, menuId: string, budget = PREVIEW_CHARS): string {
  const names: string[] = []
  const seen = new Set<string>()
  const walk = (id: string): void => {
    if (seen.has(id)) return
    seen.add(id)
    const n = map.nodes[id]
    if (!n) return
    if (n.kind === 'action') names.push(n.label)
    else for (const c of n.children ?? []) walk(c)
  }
  for (const c of map.nodes[menuId]?.children ?? []) walk(c)
  let out = ''
  for (const [i, name] of names.entries()) {
    const next = out ? `${out}; ${name}` : name
    if (next.length > budget) return `${out}; and ${names.length - i} more`
    out = next
  }
  return out
}

/** Characters of preview per menu option: enough to name every workspace of a 60-workspace map. */
export const PREVIEW_CHARS = 2400

function describe(n: NavNode | undefined, id: string, map: NavMap): string {
  if (id === CONTROL_NONE) return 'None of these: nothing here fits what was said'
  if (id === CONTROL_BACK) return 'Back: go up to the previous list'
  if (!n) return id
  const kind = n.kind === 'menu' ? 'Menu' : n.action?.type === 'workspace.open' ? 'Workspace' : n.action?.type === 'terminal.focus' ? 'Terminal' : n.action?.type === 'chat.open' ? 'Chat' : 'Action'
  const base = `${kind}: ${n.label}${n.hint ? ` (${n.hint})` : ''}`
  return n.kind === 'menu' ? `${base}. Contains: ${preview(map, n.id)}` : base
}

export function stateText(utterance: string, map: NavMap, path: string[]): string {
  const where = path.map((id) => map.nodes[id]?.label ?? id).join(' > ')
  return `<said>${utterance}</said>\nCurrent list: ${where}`
}

export function buildRequest(cfg: DecisionConfig, utterance: string, map: NavMap, path: string[], options: Option[]): DecisionRequest {
  return {
    model: cfg.model,
    state: stateText(utterance, map, path),
    questions: { next: { type: 'choice', instructions: INSTRUCTIONS, criteria: Object.fromEntries(options.map((o) => [o.key, o.text])) } }
  }
}

type Fetch = typeof fetch

export async function decide(cfg: DecisionConfig, req: DecisionRequest, fetchImpl: Fetch = fetch): Promise<DecisionResponse> {
  const t0 = performance.now()
  const ctl = new AbortController()
  const timer = setTimeout(() => ctl.abort(), cfg.timeoutMs ?? 20000)
  try {
    const headers: Record<string, string> = { 'content-type': 'application/json' }
    if (cfg.apiKey) headers.authorization = `Bearer ${cfg.apiKey}`
    const base = cfg.url.replace(/\/+$/, '')
    if (cfg.protocol === 'jev') {
      const r = await fetchImpl(`${base}/decide`, { method: 'POST', headers, body: JSON.stringify(req), signal: ctl.signal })
      if (!r.ok) throw new Error(`decision server: HTTP ${r.status} ${(await r.text()).slice(0, 200)}`)
      const body = (await r.json()) as { answers: Record<string, DecisionAnswer> }
      return { answers: body.answers, latencyMs: performance.now() - t0, raw: body }
    }
    const q = req.questions.next
    const keys = Object.keys(q.criteria)
    const listing = keys.map((k) => `${k}: ${q.criteria[k]}`).join('\n')
    const body = {
      model: cfg.model,
      temperature: 0,
      max_tokens: 400,
      messages: [
        { role: 'system', content: `You are a navigation decision model for the Orca app. ${q.instructions} Answer only with JSON: {"choice": "<option key>"}.` },
        { role: 'user', content: `${req.state}\n\nOptions:\n${listing}` }
      ],
      response_format: {
        type: 'json_schema',
        json_schema: {
          name: 'decision',
          strict: true,
          schema: { type: 'object', properties: { choice: { type: 'string', enum: keys } }, required: ['choice'], additionalProperties: false }
        }
      },
      ...cfg.extraBody
    }
    const r = await fetchImpl(`${base}/chat/completions`, { method: 'POST', headers, body: JSON.stringify(body), signal: ctl.signal })
    const text = await r.text()
    if (!r.ok) throw new Error(`decision model: HTTP ${r.status} ${text.slice(0, 300)}`)
    const json = JSON.parse(text) as { choices?: { message?: { content?: string } }[] }
    const choice = parseChoice(json.choices?.[0]?.message?.content ?? '', keys)
    if (!choice) throw new Error(`decision model gave no valid option: ${(json.choices?.[0]?.message?.content ?? '').slice(0, 200)}`)
    return { answers: { next: { choice } }, latencyMs: performance.now() - t0, raw: json }
  } finally {
    clearTimeout(timer)
  }
}

/** The option key in a model's reply: strict JSON first, then the first `oN` it mentions. */
export function parseChoice(content: string, keys: string[]): string | null {
  const valid = new Set(keys)
  try {
    const m = /\{[\s\S]*\}/.exec(content)
    const v = m ? (JSON.parse(m[0]) as { choice?: unknown }).choice : undefined
    if (typeof v === 'string' && valid.has(v)) return v
  } catch {
    /* fall through */
  }
  for (const m of content.matchAll(/\bo(\d{1,3})\b/g)) if (valid.has(`o${m[1]}`)) return `o${m[1]}`
  return null
}

export type Step = { menu: string; options: number; choice: string; chosenId: string; latencyMs: number }
export type Outcome = { result: 'action' | 'none' | 'error'; nodeId?: string; steps: Step[]; error?: string; totalMs: number }

/**
 * Walks the map from the root: ask, descend into a chosen menu, stop at an action, at "none", or
 * after maxSteps. "Back" goes up one level (and costs a step).
 */
export async function navigate(
  map: NavMap,
  utterance: string,
  ask: (req: DecisionRequest) => Promise<DecisionResponse>,
  cfg: DecisionConfig,
  maxSteps = 5
): Promise<Outcome> {
  const t0 = performance.now()
  const path = [map.rootId]
  const steps: Step[] = []
  try {
    while (steps.length < maxSteps) {
      const menu = path[path.length - 1]
      const options = optionsFor(map, menu, path.length - 1)
      const res = await ask(buildRequest(cfg, utterance, map, path, options))
      const key = res.answers.next?.choice
      const opt = options.find((o) => o.key === key)
      if (!opt) throw new Error(`unknown option ${key}`)
      steps.push({ menu, options: options.length, choice: key, chosenId: opt.id, latencyMs: res.latencyMs })
      if (opt.id === CONTROL_NONE) return { result: 'none', steps, totalMs: performance.now() - t0 }
      if (opt.id === CONTROL_BACK) {
        path.pop()
        continue
      }
      const node = map.nodes[opt.id]
      if (node.kind === 'action') return { result: 'action', nodeId: node.id, steps, totalMs: performance.now() - t0 }
      path.push(node.id)
    }
    return { result: 'none', steps, error: 'too many steps', totalMs: performance.now() - t0 }
  } catch (err) {
    return { result: 'error', steps, error: err instanceof Error ? err.message : String(err), totalMs: performance.now() - t0 }
  }
}
