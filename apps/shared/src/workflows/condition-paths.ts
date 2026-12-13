import { type Edge, type Run, type TestPins } from './model'
import type { BlockFields } from './plugin-blocks'

type Example = { path: string; value: unknown }
const MAX_OPTIONS = 240
const MAX_DEPTH = 12

/** Index all possible predecessors, starting with the draft's direct connections. */
function upstream(edges: Edge[], target: string) {
  const incoming = new Map<string, string[]>()
  for (const { source, target: destination } of edges) {
    const parents = incoming.get(destination) ?? []
    parents.push(source)
    incoming.set(destination, parents)
  }
  const direct = incoming.get(target) ?? []
  const visited = new Set([target])
  const pending = [...direct]
  for (const id of pending) {
    if (visited.has(id)) {
      continue
    }
    visited.add(id)
    pending.push(...(incoming.get(id) ?? []))
  }
  visited.delete(target)
  return { direct: new Set(direct), upstream: visited }
}

/** Add paths from shallow to deep. Skip keys the workflow's dot syntax cannot address. */
function expand(examples: Example[], arrayOnly: boolean) {
  const options = new Map<string, string>()
  let level = examples
  for (let depth = 0; level.length && depth <= MAX_DEPTH && options.size < MAX_OPTIONS; depth++) {
    const next: Example[] = []
    for (const { path, value } of level) {
      if (
        (path !== 'payload' || arrayOnly) &&
        (!arrayOnly || Array.isArray(value)) &&
        !options.has(path) &&
        options.size < MAX_OPTIONS
      ) {
        options.set(path, value === null ? 'null' : Array.isArray(value) ? 'array' : typeof value)
      }
      if (value === null || typeof value !== 'object' || next.length >= MAX_OPTIONS) {
        continue
      }
      for (const key of Object.keys(value)) {
        if (!key || key.includes('.')) {
          continue
        }
        next.push({ path: `${path}.${key}`, value: (value as Record<string, unknown>)[key] })
        if (next.length >= MAX_OPTIONS) {
          break
        }
      }
    }
    level = next
  }
  return options
}

/** Suggest readable paths for the current graph from the editor payload, run, and pins. */
export function conditionPaths(
  edges: Edge[],
  target: string,
  payload: string,
  pins: TestPins,
  run?: Run,
  arrayOnly = false,
  includeLoopBody = false,
  schemas: BlockFields = []
): Map<string, string> {
  const examples: Example[] = []
  try {
    examples.push({ path: 'payload', value: JSON.parse(payload) })
  } catch {
    /* The sample may be mid-edit. */
  }
  if (run) {
    examples.push({ path: 'payload', value: run.payload })
  }
  const ancestry = upstream(edges, target)
  const body = new Set<string>()
  if (includeLoopBody) {
    const pending = edges
      .filter(edge => edge.source === target && edge.sourceHandle === 'item')
      .map(edge => edge.target)
    for (const id of pending) {
      if (id === target || body.has(id)) {
        continue
      }
      body.add(id)
      pending.push(...edges.filter(edge => edge.source === id).map(edge => edge.target))
    }
  }
  for (const id of new Set([...ancestry.upstream, ...body])) {
    const row = run?.nodes[id]
    const entersItem = edges.some(
      edge =>
        edge.source === id &&
        edge.sourceHandle === 'item' &&
        (edge.target === target || ancestry.upstream.has(edge.target))
    )
    const item = entersItem ? (row?.last_item ?? run?.loops?.[id]?.iterations.at(-1)?.input) : undefined
    const example = Object.hasOwn(pins, id) ? pins[id] : item ? { output: item } : row
    if (!example || !Object.hasOwn(example, 'output')) {
      continue
    }
    if (ancestry.direct.has(id)) {
      examples.push({ path: `inputs.${id}`, value: example.output })
    }
    examples.push({ path: `outputs.${id}`, value: example.output })
  }

  return withSchemas(expand(examples, arrayOnly), schemas, ancestry, arrayOnly)
}

/** Include only reachable plugin fields of the requested type. */
function withSchemas(
  result: Map<string, string>,
  schemas: BlockFields,
  ancestry: ReturnType<typeof upstream>,
  arrayOnly: boolean
) {
  for (const { id, trigger, fields } of schemas) {
    if (!ancestry.upstream.has(id)) {
      continue
    }

    for (const [name, type] of Object.entries(fields)) {
      if (arrayOnly && type !== 'array') {
        continue
      }

      if (trigger) {
        result.set(`payload.${name}`, type)
      }

      if (ancestry.direct.has(id)) {
        result.set(`inputs.${id}.${name}`, type)
      }
      result.set(`outputs.${id}.${name}`, type)
    }
  }

  return result
}
