import { memo } from 'react'
import { Block, type BlockProps } from 'streamdown'

type BlockPluginList = NonNullable<BlockProps['rehypePlugins']>
type BlockPluginEntry = BlockPluginList[number]
type BoundPlugin = (this: unknown) => unknown

const boundPluginLists = new WeakMap<object, BlockPluginList>()
const boundPluginTuples = new WeakMap<object, BoundPlugin>()

// Streamdown's ProcessorCache keys tuple plugins (`[fn, options]`) by JSON
// serializing `options` on every render of a streaming Block — including
// rehype-sanitize's schema and harden's config — because each render creates a
// new props object. Binding each tuple to a memoized function switches the key
// to an O(1) WeakMap id while preserving `this` for unified's `.use()`.
// Bare functions (such as rehypeRaw) stay untouched.
function bindPluginEntry(entry: BlockPluginEntry): BlockPluginEntry {
  if (!Array.isArray(entry) || typeof entry[0] !== 'function') {
    return entry
  }

  const cached = boundPluginTuples.get(entry)

  if (cached) {
    return cached as unknown as BlockPluginEntry
  }

  const [plugin, ...options] = entry as [(this: unknown, ...args: unknown[]) => unknown, ...unknown[]]
  const bound: BoundPlugin = function boundPlugin(this: unknown) {
    return plugin.apply(this, options)
  }

  boundPluginTuples.set(entry, bound)

  return bound as unknown as BlockPluginEntry
}

function bindPluginList<T extends BlockProps['rehypePlugins']>(list: T): T {
  if (!list || list.length === 0) {
    return list
  }

  const cached = boundPluginLists.get(list)

  if (cached) {
    return cached as T
  }

  let changed = false
  const next = list.map(entry => {
    const bound = bindPluginEntry(entry)

    if (bound !== entry) {
      changed = true
    }

    return bound
  })
  const result = (changed ? next : list) as BlockPluginList

  boundPluginLists.set(list, result)

  return result as T
}

function shallowEqualComponents(a: BlockProps['components'], b: BlockProps['components']): boolean {
  if (a === b) {
    return true
  }

  if (!a || !b) {
    return false
  }

  const keysA = Object.keys(a)

  if (keysA.length !== Object.keys(b).length) {
    return false
  }

  return keysA.every(key => Object.hasOwn(b, key) && a[key] === b[key])
}

function sameBlockProps(prev: BlockProps, next: BlockProps): boolean {
  return (
    prev.content === next.content &&
    prev.shouldNormalizeHtmlIndentation === next.shouldNormalizeHtmlIndentation &&
    prev.index === next.index &&
    prev.isIncomplete === next.isIncomplete &&
    prev.dir === next.dir &&
    prev.rehypePlugins === next.rehypePlugins &&
    prev.remarkPlugins === next.remarkPlugins &&
    Boolean(prev.animatePlugin) === Boolean(next.animatePlugin) &&
    shallowEqualComponents(prev.components, next.components)
  )
}

export const CachedPluginBlock = memo(function CachedPluginBlock({
  rehypePlugins,
  remarkPlugins,
  ...props
}: BlockProps) {
  return (
    <Block {...props} rehypePlugins={bindPluginList(rehypePlugins)} remarkPlugins={bindPluginList(remarkPlugins)} />
  )
}, sameBlockProps)
