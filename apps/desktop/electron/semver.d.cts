declare module 'semver' {
  export function compare(left: string, right: string): number

  export class SemVer {
    constructor(version: string)
    readonly version: string
    readonly raw: string
    readonly build: readonly string[]
  }

  export function parse(version: string | SemVer): SemVer | null
  export function eq(a: string | SemVer, b: string | SemVer): boolean
  export function gt(a: string | SemVer, b: string | SemVer): boolean
}
