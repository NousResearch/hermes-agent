import { withInkSuspended } from '@hermes/ink'

import { launchHermesCommand, type LaunchResult } from './externalCli.js'

export interface ModelAuthHandoffOptions {
  launcher?: (args: string[]) => Promise<LaunchResult>
  suspend?: typeof withInkSuspended
}

/** Run the interactive `hermes model` wizard from inside the picker.
 *
 *  OAuth / device-code providers need a terminal the wizard owns, so Ink has to
 *  let go of stdin/stdout for the duration. The caller refreshes the picker
 *  afterwards: the provider that just authenticated becomes selectable. */
export async function runModelAuthHandoff({
  launcher = launchHermesCommand,
  suspend = withInkSuspended
}: ModelAuthHandoffOptions = {}): Promise<LaunchResult> {
  let result: LaunchResult = { code: null }

  await suspend(async () => {
    result = await launcher(['model'])
  })

  return result
}
