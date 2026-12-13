// The panel <-> worker contract (and what `orca plugin dev request` can call).
import type { Catalog } from './catalog.ts'
import type { NavMap, Snapshot } from './map.ts'
import type { Outcome } from './decide.ts'

/** `blocked`: the model found it, but Orca won't let a plugin go there (e.g. another server). */
export type GoResult = Outcome & { utterance: string; label?: string; performed?: string; blocked?: string; dryRun?: boolean }
export type MapSummary = { orcaVersion: string; hostApi: string; builtAt: number; nodes: number; actions: number; rebuiltBecause?: string; dirty: boolean }

declare module 'orca' {
  interface PluginRequests {
    'nav.summary': { output: MapSummary }
    'nav.rebuild': { output: MapSummary }
    'nav.map': { output: NavMap }
    /** The raw inputs of the map, for the offline evaluation's fixture. */
    'nav.inputs': { output: { snapshot: Snapshot; catalog: Catalog } }
    /** Performs one action directly (debug and evaluation). */
    'nav.perform': { input: { nodeId: string }; output: { performed: string } }
    /** Sets plugin settings (setup from the CLI: `orca plugin dev request . nav.configure --data '{...}'`). */
    'nav.configure': { input: Record<string, string | number | boolean>; output: { ok: true } }
    'nav.debug': { output: { env: Record<string, string>; execPath: string } }
    'nav.go': { input: { utterance: string; dryRun?: boolean }; output: GoResult }
  }
  interface PluginPanelEvents {
    'nav.result': GoResult
  }
}
