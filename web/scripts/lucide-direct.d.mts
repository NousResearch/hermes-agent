import type { Plugin } from "vite";

export function rewriteLucideImports(
  code: string,
  iconMap: Map<string, string> | null,
): string | null;

export function lucideDirectImports(cwd: string): Plugin;
