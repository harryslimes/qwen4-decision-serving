// The static half of the navigation map, generated from Orca itself rather than written by hand.
//
// Orca ships the plugin host API as typings (resources/plugins/types/orca-host.d.ts); the
// `commands.run` method lists, as a string union, every built-in action a plugin may run. Each
// Orca update rewrites that file, so parsing it is how the map learns about added, renamed or
// removed actions. Labels are derived from the action ids; ALIASES only adds spoken synonyms and
// never decides what exists, so an action Orca adds tomorrow still appears (with a derived label).
import { createHash } from 'node:crypto'
import { existsSync, readFileSync } from 'node:fs'
import { dirname, join } from 'node:path'

export type CatalogAction = { action: string; label: string; hint: string }
export type Catalog = {
  /** Host API version the typings declare, e.g. "1.10". */
  hostApi: string
  /** sha256 of the typings file: changes whenever Orca changes its plugin surface. */
  hash: string
  /** Where it was read from, for the logs. */
  source: string
  actions: CatalogAction[]
  /** Every host method the typings declare, so the map can tell which navigations exist. */
  methods: string[]
}

// Spoken synonyms. Keyed by action id; an id missing here still gets a derived label.
const ALIASES: Record<string, string> = {
  'worktree.history.back': 'go back, previous workspace, last place',
  'worktree.history.forward': 'go forward, next workspace',
  'sidebar.left.toggle': 'left sidebar, workspace list, hide or show sidebar',
  'sidebar.sleepingWorkspaces.toggle': 'sleeping workspaces, asleep, hibernated',
  'floatingWorkspace.maximize': 'maximize, full screen, floating window',
  'tab.rename': 'rename this tab, change tab name',
  'workspace.rename': 'rename this workspace',
  'workspace.openBoard': 'board, kanban, workspace board, overview of workspaces',
  'view.tasks': 'tasks, task list, to do, todos, orchestration tasks',
  'sidebar.right.toggle': 'right sidebar, right panel',
  'sidebar.explorer.toggle': 'file explorer, files, file tree',
  'sidebar.search.toggle': 'search, find in files, grep',
  'sidebar.sourceControl.toggle': 'source control, git, changes, diff, commit',
  'sidebar.checks.toggle': 'checks, CI, pull request checks, build status',
  'sidebar.ports.toggle': 'ports, servers, localhost, running services'
}

const WORDS: Record<string, string> = { sourceControl: 'source control', openBoard: 'open board', sleepingWorkspaces: 'sleeping workspaces' }

/** "sidebar.sourceControl.toggle" -> "Toggle source control sidebar". */
export function labelFor(action: string): string {
  const parts = action.split('.').map((p) => WORDS[p] ?? p.replace(/([a-z])([A-Z])/g, '$1 $2').toLowerCase())
  const verb = parts[parts.length - 1]
  const rest = parts.slice(0, -1)
  let text: string
  if (verb === 'toggle' && rest[0] === 'sidebar') text = `Toggle ${rest.slice(1).join(' ')} sidebar`
  else if (['toggle', 'rename', 'maximize', 'back', 'forward'].includes(verb)) text = `${verb} ${rest.join(' ')}`
  else text = parts.join(' ')
  return text.charAt(0).toUpperCase() + text.slice(1)
}

/** Parses the action union of `commands.run` and the method names out of orca-host typings. */
export function parseHostTypings(text: string, source = ''): Catalog {
  const hostApi = /Host API (\d+\.\d+)/.exec(text)?.[1] ?? 'unknown'
  const hash = createHash('sha256').update(text).digest('hex').slice(0, 16)
  const methods = [...text.matchAll(/^\s{4}"([a-zA-Z]+\.[a-zA-Z.]+)": \{/gm)].map((m) => m[1])
  const start = text.indexOf('"commands.run"')
  const actions: CatalogAction[] = []
  if (start >= 0) {
    const params = /params:\s*\{\s*action:\s*([^}]+)\}/.exec(text.slice(start, start + 4000))?.[1] ?? ''
    for (const m of params.matchAll(/"([^"]+)"/g)) {
      actions.push({ action: m[1], label: labelFor(m[1]), hint: ALIASES[m[1]] ?? '' })
    }
  }
  return { hostApi, hash, source, actions, methods }
}

/** Where the running Orca keeps its plugin typings, best guess first. */
export function typingsCandidates(env = process.env, execPath = process.execPath, pluginDir = ''): string[] {
  const out: string[] = []
  const res = (process as unknown as { resourcesPath?: string }).resourcesPath
  if (res) out.push(join(res, 'plugins', 'types', 'orca-host.d.ts'))
  // The bundled Node runtime lives at resources/node-runtime/bin/node.
  out.push(join(dirname(dirname(dirname(execPath))), 'plugins', 'types', 'orca-host.d.ts'))
  if (env.ORCA_RESOURCES_PATH) out.push(join(env.ORCA_RESOURCES_PATH, 'plugins', 'types', 'orca-host.d.ts'))
  // `orca plugin dev load` rewrites these for the Orca that loaded the folder.
  if (pluginDir) out.push(join(pluginDir, '.orca', 'types', 'orca-host', 'index.d.ts'))
  return out
}

export function loadCatalog(candidates: string[]): Catalog | null {
  for (const p of candidates) {
    try {
      if (existsSync(p)) {
        const cat = parseHostTypings(readFileSync(p, 'utf8'), p)
        if (cat.actions.length) return cat
      }
    } catch {
      /* try the next one */
    }
  }
  return null
}
