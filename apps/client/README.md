# @nousresearch/hermes-client

The supported TypeScript client for a local [Hermes Agent](https://github.com/NousResearch/hermes-agent)
gateway. Your Node program attaches to a profile's gateway, starts or resumes threads, streams
replies, cancels turns, answers approvals, and keeps its turns across a dropped connection. It has no
runtime dependencies and needs Node 22 or later and Hermes installed on the machine (the `hermes`
command). You do not need a Hermes checkout.

```ts
import { HermesClient } from '@nousresearch/hermes-client'

const client = await HermesClient.connect({
  profile: 'work',                                   // omit for the active profile
  client: { name: 'my-tool', version: '1.0.0' },     // attribution only, never a permission
  onApproval: request => (request.command?.startsWith('git ') ? 'once' : 'deny')
})

const thread = await client.startThread({ cwd: '/path/to/repo' })
const result = await thread.run('Run the tests and summarise the failures', {
  onText: text => process.stdout.write(text),
  signal: AbortSignal.timeout(10 * 60_000)          // aborting cancels the turn
})

console.log(result.outcome, result.text)
client.close()
```

## What it does

- **Profile-aware attach.** Each connection comes from `hermes [-p <profile>] gateway attach --json`,
  which starts the profile's gateway when none runs and hands out a single-use ticket. The client
  checks that the grant belongs to the profile you named, and a reconnect that lands on another
  profile is refused (`ProfileMismatchError`). To dial through a tunnel or proxy, wrap the default:
  `attach: wrap(hermesAttach({ profile }))`.
- **Threads and turns.** `startThread({ cwd })` creates a conversation; `resumeThread(id)` reopens one
  by its id. `thread.run(text)` resolves with the turn's final reply and the gateway's outcome
  (`completed`, `interrupted`, `failed`, ...). Prompts sent while a turn runs queue in order.
- **Cancellation.** Abort the `signal` you passed to `run` and the turn is cancelled; `run` then
  resolves with the gateway's outcome for it. A stop the connection dropped is sent again once it is
  back, until the gateway acknowledges it or the turn ends.
- **Approvals.** `onApproval` is called once for each command the agent needs permission for and
  returns one of `request.choices` (`once`, `session`, `always`, `deny`). With no callback, or when it
  throws, the request is denied: nothing is approved on your behalf. An approval opened while the
  connection was down is asked after the reconnect, and an answer the drop swallowed is resent
  without asking again.
- **Reconnects.** A dropped connection is redialed with backoff. Running turns are not lost: the client
  subscribes to the thread again and settles each turn from the gateway's saved receipt, so `run`
  still resolves with the complete reply. Idle threads subscribe again before their next prompt. A
  prompt whose submit was cut off is resent with the same input id, which the gateway admits only
  once. `onConnection` reports each drop and recovery.
- **Lost turns.** When the gateway itself restarts mid-turn, that turn neither finished nor will be
  re-run, and `run` rejects with a `LostTurnError` naming it. Prompts queued behind it wait until you
  call `thread.discardLostTurn(error)`; send the prompt again with `run` if it still matters.
- **Releasing threads.** The client keeps each thread it started or resumed so it can follow it across
  reconnects. `thread.release()` forgets a finished one and drops its gateway subscription; a
  long-running integration that opens a thread per job should release it afterwards. Wait for all
  `run()` calls to settle first, including prompts still being submitted. A released thread cannot
  accept new prompts. If the approval callback throws or rejects, the client answers `deny`.
- **Compatibility.** Each gateway is checked before use. One this version cannot work with is refused
  with an `IncompatibleGatewayError` that says what to update, and the client stops instead of
  retrying.

## Compatibility

| Client | Hermes | Wire | Requires | Uses when offered |
|---|---|---|---|---|
| 0.1.x | v0.23.1 or later | `hermes-gateway-v1` | `durable-admission-v1`, `event-replay-v1` | `client-identity-v1` |

`COMPATIBILITY` exports this table and `incompatibility(capabilities)` applies it. A Hermes older than
v0.23.1 has no `hermes gateway attach`, and the client reports that as soon as it tries to connect.

## Errors

| Error | When | Retrying helps? |
|---|---|---|
| `IncompatibleGatewayError` | The gateway or the `hermes` CLI is too old | No: update Hermes |
| `ProfileMismatchError` | The grant is for another profile than the one asked for | No |
| `AttachError` | No `hermes` on PATH, or no ready gateway before `connectTimeoutMs` | Yes, once the cause is fixed |
| `LostTurnError` | A gateway restart lost a running turn (`run` rejects) | Discard it, then `run` the prompt again |

## Building the package

From a Hermes checkout: `pnpm --filter @nousresearch/hermes-client build` stages the package in
`apps/client/dist/package`, and `npm pack apps/client/dist/package` (run outside the checkout) makes the
tarball. `npm install ./nousresearch-hermes-client-0.1.0.tgz` installs it into any Node project.
