const fs = require('node:fs')
const path = require('node:path')
const rules = require('./known-failures.json')

// A signature is a pattern over the rule's own `log`, or `{ log, pattern }` naming another
// collected log. `{{name}}` in a pattern is replaced by that context value (regex-escaped), so a
// rule can tie its evidence to this attempt (e.g. the waiter's parent is the OLD app's pid);
// a placeholder the harness did not supply never matches.
function compile(pattern, context) {
  let missing = false
  const source = pattern.replace(/\{\{(\w+)\}\}/g, (_whole, name) => {
    const value = context[name]
    if (value === undefined || value === null || value === '') { missing = true; return '' }
    return String(value).replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
  })
  return missing ? null : new RegExp(source, 'i')
}

function evidenceMatches(rule, entry, logs, context) {
  const { log, pattern } = typeof entry === 'string' ? { log: rule.log, pattern: entry } : entry
  const regex = compile(pattern, context)
  return regex ? regex.test(logs[log] || '') : null
}

function matchKnownFailure({ platform, phase, commit, installMethod, updateMethod, error, logs, context = {} }) {
  if (phase !== 'update' || !/^[0-9a-f]{40}$/.test(commit || '')) return null
  return rules.find(rule =>
    (rule.platforms || ['windows']).includes(platform) &&
    rule.commits.includes(commit) &&
    rule.cases.some(([install, update]) => install === installMethod && update === updateMethod) &&
    rule.errors.some(pattern => new RegExp(pattern).test(error || '')) &&
    rule.signatures.every(entry => evidenceMatches(rule, entry, logs, context) === true) &&
    // `absent`: lines that would mean a different story (the waiter lived on, retried, launched).
    (rule.absent || []).every(entry => evidenceMatches(rule, entry, logs, context) === false),
  ) || null
}

function readOptional(file) {
  try { return fs.readFileSync(file, 'utf8').replace(/^\uFEFF/, '') } catch (error) {
    if (error.code === 'ENOENT') return ''
    throw error
  }
}

function readJson(file) {
  return JSON.parse(fs.readFileSync(file, 'utf8').replace(/^\uFEFF/, ''))
}

// Each harness keeps its own work-root layout: shas.json + hermes-home on
// windows-e2e.ps1, shas.env + home/.hermes on macos-desktop-e2e.sh, and
// known-failure-state.json + proof/update-evidence on windows-bundled-e2e.ps1.
const WORK_ROOTS = {
  windows: root => ({
    platform: 'windows',
    state: readJson(path.join(root, 'shas.json')),
    logs: {
      update: readOptional(path.join(root, 'logs', 'update.log')),
      desktop: readOptional(path.join(root, 'hermes-home', 'logs', 'desktop.log')),
    },
  }),
  macos: root => {
    const env = Object.fromEntries(fs.readFileSync(path.join(root, 'shas.env'), 'utf8')
      .split(/\r?\n/).filter(line => line.includes('=')).map(line => [line.slice(0, line.indexOf('=')), line.slice(line.indexOf('=') + 1)]))
    return {
      platform: 'macos',
      state: { old: env.OLD_SHA, current: env.TARGET_SHA, old_ref: env.OLD_REF },
      logs: { bootstrap: readOptional(path.join(root, 'home', '.hermes', 'logs', 'bootstrap-installer.log')) },
    }
  },
  // The signed-package leg: the harness rotates %TEMP%\hermes-relaunch-waiter.log before the
  // click and windows-update-evidence.ps1 copies the fresh one here with this leg's AppX events.
  'windows-bundled': root => {
    const evidence = path.join(root, 'proof', 'update-evidence')
    const state = readJson(path.join(root, 'known-failure-state.json'))
    return {
      platform: 'windows',
      state,
      context: { oldPid: state.old_pid },
      logs: {
        waiter: readOptional(path.join(evidence, 'hermes-relaunch-waiter.log')),
        appx: readOptional(path.join(evidence, 'Microsoft-Windows-AppXDeploymentServer_Operational.txt')),
      },
    }
  },
}

function classifyWorkRoot(root, installMethod, updateMethod, error, layout = 'windows') {
  const read = WORK_ROOTS[layout]
  if (!read) throw new Error(`unknown work-root layout: ${layout}`)
  const { platform, state, logs, context } = read(root)
  const rule = matchKnownFailure({
    platform, phase: 'update', commit: state.old, installMethod, updateMethod, error, logs, context,
  })
  if (!rule) return null
  return {
    id: rule.id, title: rule.title, explanation: rule.explanation, evidence: rule.evidence,
    commit: state.old, target: state.current, installRef: state.old_ref,
    installMethod, updateMethod, error,
  }
}

module.exports = { matchKnownFailure, classifyWorkRoot, rules }

if (require.main === module) {
  const [root, install, update, error, layout] = process.argv.slice(2)
  try {
    const receipt = classifyWorkRoot(root, install, update, error, layout || 'windows')
    if (!receipt) process.exitCode = 1
    else {
      fs.writeFileSync(path.join(root, 'known-failure.json'), JSON.stringify(receipt, null, 2) + '\n')
      console.log(JSON.stringify(receipt))
    }
  } catch (error) {
    console.error(`known-failure classification failed: ${error.message}`)
    process.exitCode = 2
  }
}
