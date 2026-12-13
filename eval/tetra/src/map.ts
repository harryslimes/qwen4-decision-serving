// The navigation map: every place and action reachable now, as a tree of menus whose leaves are
// actions Orca's plugin API can perform. Pure: it is built from a Snapshot (live reads) and a
// Catalog (generated from Orca's typings), so it can be tested and evaluated without Orca.
import type { Catalog } from './catalog.ts'

export const MAP_SCHEMA = 1
/** Bump when buildMap's output changes for the same inputs: stored maps then count as dirty. */
export const GENERATOR_VERSION = 4
/** JEV-style cap: options per question, controls included. */
export const MAX_OPTIONS = 256

export type NavAction =
  | { type: 'commands.run'; action: string }
  | { type: 'workspace.open'; workspaceId: string; environment?: string; server?: string; elsewhere?: boolean }
  | { type: 'terminal.focus'; terminalId: string; workspaceId?: string }
  // Orca can't focus a chat tab from a plugin: this opens its workspace, and says so.
  | { type: 'chat.open'; workspaceId: string; sessionId: string }

export type NavNode = {
  /** Stable across rebuilds: derived from Orca's own ids, never from position. */
  id: string
  kind: 'menu' | 'action'
  /** What the person would call it ("Voice nav plugin spike"). */
  label: string
  /** Extra words the decision model may match on: project, branch, status, synonyms. */
  hint?: string
  /** Menus only: child node ids, in display order. */
  children?: string[]
  action?: NavAction
  /** 'live' nodes come from current app state; 'static' from the catalog. */
  source: 'static' | 'live'
}

export type NavMap = {
  schema: number
  generator: number
  /** What the map was built against; a change in any of these marks it dirty. */
  orcaVersion: string
  hostApi: string
  catalogHash: string
  builtAt: number
  /** Set when Orca's version changes or a live event says the names are stale. */
  dirty: boolean
  dirtyReason?: string
  rootId: string
  nodes: Record<string, NavNode>
}

export type SnapWorkspace = {
  id: string
  name: string
  kind: 'worktree' | 'folder'
  project?: string | null
  projectId?: string | null
  path: string
  branch: string | null
  state?: string
  lastActivityAt?: number | null
  /** Paired Orca server the workspace lives on (CLI environment id and name), when known. */
  environment?: string
  server?: string
  /** On a paired server other than the one on screen: a plugin can't take the desktop there. */
  elsewhere?: boolean
}
export type Snapshot = {
  orcaVersion: string
  projects: { id: string; name: string; hidden?: boolean }[]
  workspaces: SnapWorkspace[]
  focused: { workspaceId?: string; displayName: string; terminals: { id: string; title?: string }[] } | null
  /** Chat tabs by workspace, from Orca's profile (undocumented; may be empty). */
  chats: { workspaceId: string; sessionId: string; label: string }[]
}

export type BuildOptions = {
  /** Options per menu, controls included (at most 256). */
  maxOptions?: number
  /** How many recently active workspaces to repeat at the top level. */
  recent?: number
  now?: number
}

/** Ids reserved for the controls every menu gets at decision time. */
export const CONTROL_NONE = 'ctl:none'
export const CONTROL_BACK = 'ctl:back'

function slug(s: string): string {
  return s.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '').slice(0, 40) || 'x'
}

export function buildMap(snap: Snapshot, catalog: Catalog, opts: BuildOptions = {}): NavMap {
  const cap = Math.min(opts.maxOptions ?? MAX_OPTIONS, MAX_OPTIONS)
  const nodes: Record<string, NavNode> = {}
  const add = (n: NavNode): string => {
    nodes[n.id] = n
    return n.id
  }

  // --- static: Orca's built-in views and actions, from the catalog
  const commandIds = catalog.actions.map((a) =>
    add({ id: `cmd:${a.action}`, kind: 'action', label: a.label, hint: a.hint || undefined, action: { type: 'commands.run', action: a.action }, source: 'static' })
  )

  // --- live: workspaces, grouped by project
  const projectName = new Map(snap.projects.map((p) => [p.id, p.name]))
  const wsNode = (w: SnapWorkspace): string => {
    const proj = w.project ?? (w.projectId ? projectName.get(w.projectId) : undefined)
    const bits = [
      proj ? `project ${proj}` : w.kind === 'folder' ? 'folder' : '',
      w.branch ? `branch ${w.branch}` : '',
      w.state && w.state !== 'inactive' ? w.state : '',
      w.server ? `on server ${w.server}${w.elsewhere ? ' (not the one on screen)' : ''}` : ''
    ].filter(Boolean)
    // "main" or a branch name says little out loud: lead with the project then.
    const generic = !w.name || /^(main|master|develop|trunk)$/i.test(w.name) || w.name === w.branch
    const label = generic && proj ? `${proj} (${w.name || w.branch})` : w.name
    return add({ id: `ws:${w.id}`, kind: 'action', label, hint: bits.join(', ') || undefined, action: { type: 'workspace.open', workspaceId: w.id, ...(w.environment ? { environment: w.environment, server: w.server, elsewhere: !!w.elsewhere } : {}) }, source: 'live' })
  }
  const wsIds = snap.workspaces.map(wsNode)

  const byProject = new Map<string, string[]>()
  for (const w of snap.workspaces) {
    const key = w.projectId ?? (w.kind === 'folder' ? 'folders' : 'other')
    byProject.set(key, [...(byProject.get(key) ?? []), `ws:${w.id}`])
  }
  const projectMenus: string[] = []
  for (const [pid, children] of byProject) {
    const name = projectName.get(pid) ?? (pid === 'folders' ? 'Folders' : 'Other workspaces')
    projectMenus.push(
      add({ id: `proj:${pid}`, kind: 'menu', label: `${name} workspaces`, hint: `project ${name}: ${children.length} workspaces`, children, source: 'live' })
    )
  }
  // One level if everything fits, else one sub-menu per project.
  const allWs = add({
    id: 'menu:workspaces',
    kind: 'menu',
    label: 'All workspaces',
    hint: 'every workspace and project in the sidebar',
    children: wsIds.length <= cap - 2 ? wsIds : projectMenus,
    source: 'live'
  })

  // --- live: the focused workspace's terminals and chats
  const hereChildren: string[] = []
  const focusedId = snap.focused?.workspaceId
  for (const t of snap.focused?.terminals ?? []) {
    hereChildren.push(
      add({ id: `term:${t.id}`, kind: 'action', label: t.title || 'Terminal', hint: 'terminal tab in this workspace', action: { type: 'terminal.focus', terminalId: t.id, workspaceId: focusedId }, source: 'live' })
    )
  }
  const chatIds: string[] = []
  for (const c of snap.chats) {
    const ws = snap.workspaces.find((w) => w.id === c.workspaceId)
    const id = add({
      id: `chat:${c.sessionId}`,
      kind: 'action',
      label: c.label || 'Chat',
      hint: `chat tab${ws ? ` in workspace ${ws.name}` : ''}`,
      action: { type: 'chat.open', workspaceId: c.workspaceId, sessionId: c.sessionId },
      source: 'live'
    })
    chatIds.push(id)
    if (focusedId && c.workspaceId === focusedId) hereChildren.push(id)
  }
  const root: string[] = []
  if (snap.focused) {
    root.push(
      add({ id: 'menu:here', kind: 'menu', label: `This workspace (${snap.focused.displayName})`, hint: 'tabs, terminals and chats of the workspace on screen', children: hereChildren, source: 'live' })
    )
  }
  if (chatIds.length) root.push(add({ id: 'menu:chats', kind: 'menu', label: 'Chats', hint: 'chat tabs in every workspace', children: chatIds, source: 'live' }))
  root.push(allWs)

  // Recently active workspaces repeat at the top, so the common case is one step.
  const recent = [...snap.workspaces]
    .filter((w) => w.lastActivityAt && !w.elsewhere)
    .sort((a, b) => (b.lastActivityAt ?? 0) - (a.lastActivityAt ?? 0))
    .slice(0, opts.recent ?? 8)
    .map((w) => `ws:${w.id}`)
  root.push(...recent, ...commandIds)

  add({ id: 'root', kind: 'menu', label: 'Orca', children: root, source: 'static' })

  const map: NavMap = {
    schema: MAP_SCHEMA,
    generator: GENERATOR_VERSION,
    orcaVersion: snap.orcaVersion,
    hostApi: catalog.hostApi,
    catalogHash: catalog.hash,
    builtAt: opts.now ?? Date.now(),
    dirty: false,
    rootId: 'root',
    nodes
  }
  enforceCap(map, cap)
  return map
}

/** Splits any menu with more than cap-2 children (two slots stay for controls) into parts. */
export function enforceCap(map: NavMap, cap: number): void {
  const room = cap - 2
  for (const node of Object.values(map.nodes)) {
    if (node.kind !== 'menu' || !node.children || node.children.length <= room) continue
    const kids = node.children
    const parts = Math.ceil(kids.length / room)
    const per = Math.ceil(kids.length / Math.min(parts, room))
    const groups: string[] = []
    for (let i = 0; i < kids.length; i += per) {
      const slice = kids.slice(i, i + per)
      const first = map.nodes[slice[0]]?.label ?? ''
      const last = map.nodes[slice[slice.length - 1]]?.label ?? ''
      // Stable id: the parent's plus the first child's id, not the page number.
      const id = `part:${node.id}:${slice[0]}`
      map.nodes[id] = { id, kind: 'menu', label: `${node.label}: ${first} to ${last}`, hint: `part of ${node.label}`, children: slice, source: node.source }
      groups.push(id)
    }
    node.children = groups
    if (groups.length > room) enforceCap(map, cap)
  }
}

/** Every action reachable from a menu, once each. */
export function leaves(map: NavMap, from = map.rootId): string[] {
  const seen = new Set<string>()
  const out: string[] = []
  const walk = (id: string): void => {
    if (seen.has(id)) return
    seen.add(id)
    const n = map.nodes[id]
    if (!n) return
    if (n.kind === 'action') out.push(id)
    else for (const c of n.children ?? []) walk(c)
  }
  walk(from)
  return out
}

/** Why a stored map can't be used as is, or null when it can. */
export function staleness(map: NavMap | null, current: { orcaVersion: string; catalogHash: string }): string | null {
  if (!map) return 'no map yet'
  if (map.schema !== MAP_SCHEMA || map.generator !== GENERATOR_VERSION) return 'map generator changed'
  if (map.orcaVersion !== current.orcaVersion) return `Orca changed from ${map.orcaVersion} to ${current.orcaVersion}`
  if (map.catalogHash !== current.catalogHash) return 'Orca plugin API changed'
  if (map.dirty) return map.dirtyReason ?? 'marked dirty'
  return null
}

export { slug }
