import type { PluginConnectorRef } from '@hermes/shared'

/** What a confirmation needs of a `plugins.manage list` row (the store's row or the wire row). */
export interface PackageRefsRow {
  connectors?: null | readonly PluginConnectorRef[]
  name: string
}

/** One name on an uninstall/disconnect confirmation, and whether the reference is only inferred. */
export interface ImpactName {
  name: string
  /** The package only mentions the app's tools: it MAY use the app. */
  uncertain: boolean
}

const byName = (a: ImpactName, b: ImpactName) =>
  Number(a.uncertain) - Number(b.uncertain) || a.name.localeCompare(b.name)

/** Installed packages (of the agent the page is scoped to) that refer to the app *slug*, declared
 *  users first. Bundled packages report none. Packages of other agents are never in *rows*, so a
 *  disconnect names only the user's own packages on this agent. */
export function packagesUsingApp(rows: readonly PackageRefsRow[], slug: string): ImpactName[] {
  return rows
    .flatMap(row => {
      const ref = row.connectors?.find(entry => entry.slug === slug)

      return ref ? [{ name: row.name, uncertain: ref.basis !== 'declared' }] : []
    })
    .sort(byName)
}

/** The apps one package refers to, named by *title*, declared ones first. */
export function appsUsedByPackage(
  row: Pick<PackageRefsRow, 'connectors'>,
  title: (slug: string) => string
): ImpactName[] {
  return (row.connectors ?? []).map(ref => ({ name: title(ref.slug), uncertain: ref.basis !== 'declared' })).sort(byName)
}

/** `A, B (may use)`: each uncertain name wrapped by the locale's *maybe* phrase. */
export function joinImpactNames(names: readonly ImpactName[], maybe: (name: string) => string): string {
  return names.map(entry => (entry.uncertain ? maybe(entry.name) : entry.name)).join(', ')
}
