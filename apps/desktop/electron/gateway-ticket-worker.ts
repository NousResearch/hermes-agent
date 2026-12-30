import { parentPort, workerData } from 'node:worker_threads'

import { startTicketChild, type TicketWorkerData } from './gateway-ticket-pipe'

const port = parentPort!
const { launch, retired }: TicketWorkerData = workerData
const stopped = () => Atomics.load(retired, 0) !== 0

if (stopped()) {
  port.close()
} else {
  const child = startTicketChild(
    launch,
    chunk => port.postMessage(chunk),
    () => port.close()
  )
  port.once('close', child.stop)
  port.on('message', (line: null | string) => {
    if (line === null || stopped()) {
      child.stop()
    } else {
      child.write(line)
    }
  })
  // Closing a bridge can race the native spawn. Never send an old request
  // after that generation was retired, even if the stop message is queued.
  if (stopped()) {
    child.stop()
  } else {
    port.postMessage(null)
  }
}
