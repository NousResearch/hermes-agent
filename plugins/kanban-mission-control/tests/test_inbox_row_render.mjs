// Render test for the Mission Control "À décider" row.
//
// Loads the REAL plugin.js (the one the desktop app runs), stubs the plugin SDK,
// renders InboxRow and DecideView with react-dom/server and asserts they show
// their content. Before the 2026-12-14 fix, 22 jsxs() calls passed their children
// as the 3rd positional argument — which is the React key, not children — so the
// whole view rendered empty boxes.
//
// Run: node plugins/kanban-mission-control/tests/test_inbox_row_render.mjs
//      (MC_PLUGIN_JS=/path/to/plugin.js to test an installed copy instead)

import { readFileSync, existsSync } from 'node:fs'
import { createRequire } from 'node:module'
import { fileURLToPath } from 'node:url'
import path from 'node:path'
import vm from 'node:vm'

const HERE = path.dirname(fileURLToPath(import.meta.url))
const PLUGIN_DIR = path.resolve(HERE, '..')
const REPO_ROOT = path.resolve(PLUGIN_DIR, '..', '..')
const PLUGIN = process.env.MC_PLUGIN_JS || path.join(PLUGIN_DIR, 'desktop', 'plugin.js')
const DESKTOP_PKG = path.join(REPO_ROOT, 'apps', 'desktop', 'package.json')

if (!existsSync(PLUGIN)) {
  console.log(`skip: no plugin.js at ${PLUGIN}`)
  process.exit(0)
}

const require = createRequire(DESKTOP_PKG)
const React = require('react')
const { jsx, jsxs } = require('react/jsx-runtime')
const { renderToStaticMarkup } = require('react-dom/server')

let source = readFileSync(PLUGIN, 'utf8')
source = source
  .replace(/import\s*\{[\s\S]*?\}\s*from\s*'react'\s*/m, '')
  .replace(/import\s*\{[\s\S]*?\}\s*from\s*'@hermes\/plugin-sdk'\s*/m, '')
  .replace(/import\s*\{[\s\S]*?\}\s*from\s*'react\/jsx-runtime'\s*/m, '')
  .replace(/export\s+default\s*\{[\s\S]*$/m, '')

const passthrough = name => function Stub(props) {
  return jsx('span', { 'data-stub': name, children: props && props.children })
}

const T = {
  inboxRec_comment_only_v2: 'REC:comment_only',
  inboxRec_open_card: 'REC:open_card',
  inboxRec_wait_external: 'REC:wait_external',
  inboxRec_comment_then_unblock_v2: 'REC:comment_then_unblock',
  inboxRec_close_via_orchestrator: 'REC:close',
  inboxRec_open_card_monitor: 'REC:monitor',
  inboxToSort: n => `${n} à trier`
}

const item = {
  board: 'subaware',
  id: 't_cf152b43',
  title: 'SB7 Services — Sentry, RevenueCat et Supabase prêts pour la release',
  assignee: 'dev-gemini',
  status: 'blocked',
  priority: 7,
  reason_kind: 'needs_decision',
  reason_label_fr: 'à décider',
  recommended_action: 'comment_only_v2',
  actionable: true,
  waiting_age_s: 5400,
  impact_children: 2,
  parents_open: 0,
  failure_class: null,
  next_due: null
}

const sandbox = {
  jsx,
  jsxs,
  useState: React.useState,
  useEffect: React.useEffect,
  useRef: React.useRef,
  useCallback: React.useCallback,
  useMemo: React.useMemo,
  usePluginI18n: () => (key, ...args) => (
    key in T ? (typeof T[key] === 'function' ? T[key](...args) : T[key]) : key),
  Badge: passthrough('Badge'),
  Codicon: passthrough('Codicon'),
  Tip: passthrough('Tip'),
  SearchField: passthrough('SearchField'),
  ScrollArea: passthrough('ScrollArea'),
  EmptyState: passthrough('EmptyState'),
  ErrorState: passthrough('ErrorState'),
  SegmentedControl: passthrough('SegmentedControl'),
  Select: passthrough('Select'),
  SelectTrigger: passthrough('SelectTrigger'),
  SelectValue: passthrough('SelectValue'),
  SelectContent: passthrough('SelectContent'),
  SelectItem: passthrough('SelectItem'),
  Separator: passthrough('Separator'),
  Skeleton: passthrough('Skeleton'),
  StatusDot: passthrough('StatusDot'),
  Input: passthrough('Input'),
  cn: (...parts) => parts.filter(Boolean).join(' '),
  haptic: () => {},
  useValue: () => null,
  useQuery: () => ({
    data: sandbox.__queryData || { items: [item], counts: { actionable: 1 }, errors: [], all_failed: false },
    isLoading: false, isError: false, error: null, refetch() {}
  }),
  useQueryClient: () => ({ invalidateQueries() {} }),
  host: { state: { connectionId: null }, navigate() {} },
  console
}
vm.createContext(sandbox)
vm.runInContext(source + '\n;globalThis.__InboxRow = InboxRow; globalThis.__DecideView = DecideView;', sandbox, { filename: PLUGIN })

let failed = 0
function check(name, ok) {
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${name}`)
  if (!ok) failed++
}

const html = renderToStaticMarkup(jsx(sandbox.__InboxRow, {
  item, now: 1797260000, snoozed: {}, snooze() {}, unsnooze() {}, snoozeOpen: false, onToggleSnooze() {}
}))
check('row: title rendered', html.includes('SB7 Services'))
check('row: board badge rendered', html.includes('subaware'))
check('row: reason label rendered', html.includes('à décider'))
check('row: recommended action rendered', html.includes('REC:comment_only'))
check('row: copy button rendered', html.includes('data-inbox-action="copy"'))
check('row: snooze button rendered', html.includes('data-inbox-action="snooze"'))
check('row: wrapper kept', html.includes('data-inbox-row="true"'))
if (!html.includes('SB7 Services')) console.log('row markup:', html.slice(0, 300))

const viewHtml = renderToStaticMarkup(jsx(sandbox.__DecideView, { connectionId: null }))
check('view: wrapper rendered', viewHtml.includes('data-inbox-view="true"'))
check('view: row title rendered', viewHtml.includes('SB7 Services'))
check('view: row actions rendered', viewHtml.includes('data-inbox-action="copy"'))
if (!viewHtml.includes('SB7 Services')) console.log('view markup:', viewHtml.slice(0, 400))

// A blocked card with NULL block_kind lands in `other`: it must be named as
// "à trier" in the headline, never silently counted as nothing to do.
sandbox.__queryData = {
  items: [{ ...item, reason_kind: 'other', reason_label_fr: 'Autres',
            recommended_action: 'open_card', actionable: false }],
  counts: { actionable: 0 }, errors: [], all_failed: false
}
const otherHtml = renderToStaticMarkup(jsx(sandbox.__DecideView, { connectionId: null }))
check('view: other items are named "à trier"', otherHtml.includes('1 à trier'))
check('view: other row rendered', otherHtml.includes('SB7 Services'))

process.exit(failed ? 1 : 0)
