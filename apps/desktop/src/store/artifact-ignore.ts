import { atom } from 'nanostores'

/** Compiled `desktop.artifacts.ignore` rules, published by the Artifacts route for both shells; the Library reads them here, not through react-query. */
export const $artifactIgnoreRules = atom<readonly RegExp[]>([])
