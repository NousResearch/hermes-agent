import type { Plugin } from 'vite'

export interface IconExportTarget {
  imported: string
  specifier: string
}

export declare function rewriteIconBarrelImports(
  code: string,
  getExports: (pkg: string) => Map<string, IconExportTarget> | null,
): string | null

export declare function directIconImports(options: { cwd: string }): Plugin
