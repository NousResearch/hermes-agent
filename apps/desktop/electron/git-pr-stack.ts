// The PR stack around one pull request: the PRs it builds on and the PRs built on
// it, walked by base/head repository id and ref through `gh api graphql`. Reads
// only; the checkout is never touched. Split from git-review-ops, which owns the
// PR node shape and the gh runner this walk shares with the PR badges.
import { type GhPrNode, ownHead, PR_NODE_FIELDS, prPayload, repoId, runGh, trunkOf } from './git-review-ops'
import { resolveRequestedPathForIpc } from './hardening'

// One request per hop, asked only when someone opens a stack, so a long chain
// is cut here and reported as such rather than walked to its end.
const PR_STACK_HOPS = 8
// Shared by the whole walk, mirroring the backend twin (which must answer
// inside the remote request timeout): each gh call gets only what is left, and
// a walk that runs out comes back marked truncated.
const PR_STACK_BUDGET_MS = 20_000
// A parent is looked for by head ref, which fork PRs share: read a wide page.
const PR_STACK_PARENT_PAGE = 25
const PR_STACK_CHILD_PAGE = 10
// A walk side's cut marker when a hop could not be read at all (gh failed, rate limit, budget):
// truthy, so the stack is still cut there, and the answer is flagged `partial` so the renderer
// neither caches it as complete nor lets it replace a complete answer.
const UNREAD = 'unread'

type Cut = boolean | typeof UNREAD

type GhAsk = (field: string) => Promise<{ hit?: unknown; id?: string } | null>

interface StackHop {
  id: string
  // GitHub has more pages than this hop read.
  more: boolean
  nodes: GhPrNode[]
}

const stackEntry = (pr: GhPrNode) => ({ ...prPayload(pr), headRepo: repoId(pr.headRepository) })

// One hop's nodes, or null when the request failed or the budget ran out.
async function stackNodes(ask: GhAsk, field: string): Promise<null | StackHop> {
  const repo = await ask(`${field} { nodes { ${PR_NODE_FIELDS} } pageInfo { hasNextPage } }`)

  const hit = repo?.hit as { nodes?: GhPrNode[]; pageInfo?: { hasNextPage?: boolean } } | null | undefined

  if (!hit) {
    return null
  }

  return { id: repoId(repo), more: Boolean(hit.pageInfo?.hasNextPage), nodes: (hit.nodes ?? []).filter(Boolean) }
}

// Toward the trunk. A PR's base names a branch of the BASE repo, so its parent
// is a PR whose head is that repo's own branch: a fork PR whose branch merely
// shares the name is never the parent. Several candidates stop the walk and
// come back as an ambiguous edge instead of a guess; a hop not read in full
// stops it as truncated, since an unread candidate could be the parent or a rival.
async function stackParents(
  ask: GhAsk,
  focus: GhPrNode
): Promise<{ above: GhPrNode[]; ambiguous: ReturnType<typeof stackEntry>[]; truncated: Cut }> {
  const above: GhPrNode[] = []
  const seen = new Set([focus.number])
  let cur = focus

  for (let hop = 0; hop < PR_STACK_HOPS; hop += 1) {
    if (!cur.baseRefName || cur.baseRefName === trunkOf(cur)) {
      return { above, ambiguous: [], truncated: false }
    }

    const read = await stackNodes(
      ask,
      `pullRequests(headRefName: ${JSON.stringify(cur.baseRefName)}, first: ${PR_STACK_PARENT_PAGE}, ` +
        'orderBy: {field: CREATED_AT, direction: DESC})'
    )

    if (!read) {
      return { above, ambiguous: [], truncated: UNREAD as Cut }
    }

    if (read.more) {
      return { above, ambiguous: [], truncated: true as Cut }
    }

    const own = read.nodes.filter(node => read.id && repoId(node.headRepository) === read.id)
    const open = own.filter(node => node.state === 'OPEN')
    const pick = open.length > 0 ? open : own

    if (pick.length > 1) {
      return { above, ambiguous: pick.map(stackEntry), truncated: false }
    }

    if (pick.length === 0 || seen.has(pick[0].number)) {
      return { above, ambiguous: [], truncated: false }
    }

    cur = pick[0]
    seen.add(cur.number)
    above.unshift(cur)
  }

  // Out of hops: cut only if the last PR read still targets something other than the trunk.
  return { above, ambiguous: [], truncated: Boolean(cur.baseRefName) && cur.baseRefName !== trunkOf(cur) }
}

// Away from the trunk while the line is single; a branch point comes back as
// `children`. Only a PR whose head is the base repo's own branch can have
// children: open PRs here targeting its branch NAME target our branch of that
// name, not the fork's. A page with more behind it keeps what it read as
// children and marks the stack truncated.
async function stackChildren(
  ask: GhAsk,
  focus: GhPrNode,
  seen: Set<number | undefined>
): Promise<{ below: GhPrNode[]; children: ReturnType<typeof stackEntry>[]; truncated: Cut }> {
  const below: GhPrNode[] = []
  let cur = focus

  // One read past the hop limit: the last PR kept may have nothing built on it, and then the
  // stack is complete, not cut.
  for (let hop = 0; hop <= PR_STACK_HOPS; hop += 1) {
    if (!ownHead(cur)) {
      return { below, children: [], truncated: false }
    }

    const read = await stackNodes(
      ask,
      `pullRequests(baseRefName: ${JSON.stringify(cur.headRefName)}, states: [OPEN], first: ${PR_STACK_CHILD_PAGE}, ` +
        'orderBy: {field: CREATED_AT, direction: ASC})'
    )

    if (!read) {
      return { below, children: [], truncated: UNREAD as Cut }
    }

    const next = read.nodes.filter(node => !seen.has(node.number))

    if (hop === PR_STACK_HOPS) {
      return { below, children: [], truncated: next.length > 0 || read.more }
    }

    if (read.more || next.length !== 1) {
      return { below, children: next.map(stackEntry), truncated: read.more }
    }

    cur = next[0]
    seen.add(cur.number)
    below.push(cur)
  }

  return { below, children: [], truncated: true }
}

// The chain of PRs a PR depends on and that depend on it, read from each PR's
// base and head repository IDs and refs, never from titles. Reads only: the
// checkout is never touched.
async function reviewPrStack(
  repoPath: string,
  ghBin: string | null | undefined,
  number: number,
  gitBin?: string | null
) {
  const notReady = { ghReady: false, stack: null }

  if (gitBin === null || !Number(number)) {
    return notReady
  }

  let cwd

  try {
    cwd = resolveRequestedPathForIpc(repoPath, { purpose: 'Review PR stack' })
  } catch {
    return notReady
  }

  const deadline = Date.now() + PR_STACK_BUDGET_MS
  const repo = await runGh(['repo', 'view', '--json', 'nameWithOwner', '-q', '.nameWithOwner'], cwd, ghBin)
  const [owner, name] = repo.stdout.trim().split('/')

  if (!repo.ok || !owner || !name) {
    return notReady
  }

  const ask: GhAsk = async field => {
    const left = deadline - Date.now()

    if (left <= 0) {
      return null
    }

    const query = `query { repository(owner: ${JSON.stringify(owner)}, name: ${JSON.stringify(name)}) { id\nhit: ${field} } }`
    const res = await runGh(['api', 'graphql', '-f', `query=${query}`], cwd, ghBin, Math.max(1_000, left))

    try {
      return res.ok ? (JSON.parse(res.stdout)?.data?.repository ?? null) : null
    } catch {
      return null
    }
  }

  const focus = (await ask(`pullRequest(number: ${Number(number)}) { ${PR_NODE_FIELDS} }`))?.hit as GhPrNode | undefined

  if (!focus?.headRefName) {
    return { ghReady: true, stack: null }
  }

  const up = await stackParents(ask, focus)
  const down = await stackChildren(ask, focus, new Set([focus.number, ...up.above.map(pr => pr.number)]))
  const chain = [...up.above, focus, ...down.below].map(stackEntry)

  return {
    ghReady: true,
    stack: {
      ambiguousParents: up.ambiguous,
      chain,
      children: down.children,
      focus: Number(focus.number),
      partial: up.truncated === UNREAD || down.truncated === UNREAD,
      root: chain[0].base,
      truncated: Boolean(up.truncated || down.truncated)
    }
  }
}

export { reviewPrStack }
