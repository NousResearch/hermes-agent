/**
 * The redesigned shell's per-module copy (`app/**\/*-copy.ts`) and language packs.
 *
 * Those modules keep an English dictionary instead of catalog keys. `redesignCopy` wraps it in a
 * resolver that layers every registered pack's `redesign.<namespace>.*` strings over it
 * (`<lang>.desktop.yaml`, `registerAppLocale`), so a pack translates the redesign the way it
 * translates the catalog. Only keys the English copy has are taken; a pack string where
 * English has a function becomes a positional `{0}`/`{1}` formatter, and an indexed key
 * (`rows.0`) replaces that tuple slot. Each resolver carries its namespace and English copy so
 * `npm run i18n:keys` exports the keys for `hermes plugins validate` (`./redesign-copy-keys`).
 */

import { type FlatMessages, formatPositional, isRecord, unflattenMessages } from '@hermes/shared/i18n'

import { $appLocaleVersion, registeredTranslations } from './registry'
import type { BundledLocale } from './types'

/** Top-level pack key the redesign's copy modules live under. `redesign.catalog`
 *  is not a module: it carries catalog keys in the redesign's wording (`./registry`). */
export const REDESIGN_COPY_ROOT = 'redesign'

export interface RedesignCopy<T> {
  (locale: string): T
  /** The English dictionary: the key set a pack can translate. */
  readonly english: T
  /** This module's segment under `redesign.` in a pack. */
  readonly namespace: string
}

function mergeCopy<T>(base: T, layer: unknown): T {
  if (typeof base === 'function') {
    return (typeof layer === 'string' ? (...args: unknown[]) => formatPositional(layer, args) : base) as T
  }

  if (typeof base === 'string') {
    return (typeof layer === 'string' ? layer : base) as T
  }

  if (Array.isArray(base) && isRecord(layer)) {
    return base.map((value, index) => (Object.hasOwn(layer, String(index)) ? mergeCopy(value, layer[index]) : value)) as T
  }

  if (isRecord(base) && isRecord(layer)) {
    const out: Record<string, unknown> = { ...base }

    for (const [key, value] of Object.entries(layer)) {
      if (Object.hasOwn(base, key)) {
        out[key] = mergeCopy(base[key], value)
      }
    }

    return out as T
  }

  return base
}

/** A pack layer's text leaves as dotted paths (tuple slots by index). */
function flattenLeaves(tree: unknown, prefix: string, out: FlatMessages): FlatMessages {
  if (typeof tree === 'string') {
    out[prefix] = tree
  } else if (Array.isArray(tree) || isRecord(tree)) {
    for (const [key, value] of Object.entries(tree)) {
      flattenLeaves(value, prefix ? `${prefix}.${key}` : key, out)
    }
  }

  return out
}

/** Each pack's `redesign.<namespace>` slice, re-split against this module's English: the registry
 *  split pack keys on every dot, but some copy keys carry dots of their own (`display.personality`). */
function packLayers(locale: string, namespace: string, english: unknown): Record<string, unknown>[] {
  return registeredTranslations(locale).flatMap(tree => {
    const root = tree[REDESIGN_COPY_ROOT]
    const layer = isRecord(root) ? root[namespace] : undefined

    return layer === undefined ? [] : [unflattenMessages(flattenLeaves(layer, '', {}), english)]
  })
}

/** A copy module's dictionaries: English only. Every other language's copy is its language pack's
 *  `redesign.<namespace>.*` strings, so a contributor adding a string writes it once, here. */
export type EnglishCopy<T> = { readonly en: T } & { readonly [L in Exclude<BundledLocale, 'en'>]?: never }

/** A copy module's resolver: the English dictionary with every pack registered for `locale`
 *  layered on. Memoized per locale and registry version, so a render reading it once per row does
 *  no work until a pack arrives or leaves. */
export function redesignCopy<T>(namespace: string, { en }: EnglishCopy<T>): RedesignCopy<T> {
  const resolved = new Map<string, { value: T; version: number }>()

  const resolve = (locale: string): T => {
    const version = $appLocaleVersion.get()
    const cached = resolved.get(locale)

    if (cached?.version === version) {
      return cached.value
    }

    // No pack for this language leaves the English dictionary itself, same object as before.
    const value = packLayers(locale, namespace, en).reduce<T>((merged, layer) => mergeCopy(merged, layer), en)

    resolved.set(locale, { value, version })

    return value
  }

  return Object.assign(resolve, { english: en, namespace })
}
