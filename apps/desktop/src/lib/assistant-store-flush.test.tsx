import { fromThreadMessageLike, getAutoStatus } from '@assistant-ui/core/internal'
import {
  type AssistantRuntime,
  AssistantRuntimeProvider,
  type ExportedMessageRepository,
  type ThreadMessage,
  useAuiState
} from '@assistant-ui/react'
import { act, cleanup, render, waitFor } from '@testing-library/react'
import { memo, type ReactNode } from 'react'
import { afterEach, expect, it } from 'vitest'

import { useIncrementalExternalStoreRuntime } from './incremental-external-store-runtime'

const COUNT = 200
const TAIL = `m-${COUNT - 1}`

function message(id: string, text: string): ThreadMessage {
  return fromThreadMessageLike(
    { role: 'assistant', content: [{ type: 'text', text }] },
    id,
    getAutoStatus(false, false, false, false, undefined)
  )
}

function repositoryOf(messages: ThreadMessage[]): ExportedMessageRepository {
  return {
    headId: messages.at(-1)?.id ?? null,
    messages: messages.map((item, index) => ({ message: item, parentId: messages[index - 1]?.id ?? null }))
  }
}

const textOf = (item: ThreadMessage | undefined) => (item?.content[0] as undefined | { text: string })?.text

/** Reads of each message's runtime state. Its store client reads once per render. */
const reads = new Map<string, number>()
let runtime: AssistantRuntime

const TailText = memo(function TailText() {
  return <>{useAuiState(state => textOf(state.thread.messages.at(-1)))}</>
})

const Everything = memo(function Everything() {
  const texts = useAuiState(state => state.thread.messages.map(textOf).join('|'))
  const draft = useAuiState(state => state.thread.composer.text)

  return <>{draft ? `${texts} > ${draft}` : texts}</>
})

function Harness({ children, repository }: { children: ReactNode; repository: ExportedMessageRepository }) {
  runtime = useIncrementalExternalStoreRuntime({
    messageRepository: repository,
    isRunning: true,
    onNew: async () => {}
  })

  const { thread } = runtime

  if (!Object.hasOwn(thread, 'countsReads')) {
    const getMessageById = thread.getMessageById

    Object.assign(thread, {
      countsReads: true,
      getMessageById(id: string) {
        const item = getMessageById(id)
        const getState = item.getState

        return Object.assign(item, {
          getState() {
            reads.set(id, (reads.get(id) ?? 0) + 1)

            return getState()
          }
        })
      }
    })
  }

  return <AssistantRuntimeProvider runtime={runtime}>{children}</AssistantRuntimeProvider>
}

afterEach(() => {
  cleanup()
  reads.clear()
})

it('a streamed delta re-renders the growing message client and none of the 199 settled ones', async () => {
  let messages = Array.from({ length: COUNT }, (_, index) => message(`m-${index}`, `body ${index}`))
  const view = render(
    <Harness repository={repositoryOf(messages)}>
      <TailText />
    </Harness>
  )

  for (let delta = 0; delta < 20; delta += 1) {
    messages = [...messages.slice(0, -1), message(TAIL, `body ${delta} grows`)]
    view.rerender(
      <Harness repository={repositoryOf(messages)}>
        <TailText />
      </Harness>
    )
    // The store re-renders from a queued task, like in the app.
    await waitFor(() => expect(view.container.textContent).toBe(`body ${delta} grows`))

    if (delta === 0) {
      // The probe is wired to the clients the store really mounted, and mounting is over.
      expect(reads.size).toBe(COUNT)
      reads.clear()
    }
  }

  expect([...reads.keys()]).toEqual([TAIL])
})

it('still delivers an edit to a settled message, an append, and a removal', async () => {
  const first = [message('a', 'one'), message('b', 'two')]
  const view = render(
    <Harness repository={repositoryOf(first)}>
      <Everything />
    </Harness>
  )

  const painted = (text: string) => waitFor(() => expect(view.container.textContent).toBe(text))

  view.rerender(
    <Harness repository={repositoryOf([message('a', 'one edited'), first[1]])}>
      <Everything />
    </Harness>
  )
  await painted('one edited|two')

  view.rerender(
    <Harness repository={repositoryOf([...first, message('c', 'three')])}>
      <Everything />
    </Harness>
  )
  await painted('one|two|three')

  view.rerender(
    <Harness repository={repositoryOf([first[0]])}>
      <Everything />
    </Harness>
  )
  await painted('one')

  // Composer state is another client under the same context.
  act(() => runtime.thread.composer.setText('draft'))
  await painted('one > draft')
})
