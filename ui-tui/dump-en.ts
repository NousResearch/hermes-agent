import { en } from './src/i18n/en.ts'

function walk(value, path, out) {
  if (typeof value === 'function') {
    out[path] = { $fn: value.toString() }
    return
  }
  if (value && typeof value === 'object') {
    for (const [k, v] of Object.entries(value)) walk(v, path ? `${path}.${k}` : k, out)
    return
  }
  out[path] = value
}

const out = {}
walk(en, '', out)
process.stdout.write(JSON.stringify(out))
