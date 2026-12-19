export async function loadPackagedUpdateModules(mechanism: string) {
  if (mechanism === 'electron-updater') {
    const [electronUpdaterMod, feedConfigMod] = await Promise.all([
      import('./electron-updater-client'),
      import('./feed-config')
    ])

    return {
      electronUpdaterMod,
      appInstallerMod: null,
      storeMod: null,
      relaunchWaiterMod: null,
      feedConfigMod,
      packageGatewaysMod: null,
      externalMod: null
    }
  }

  if (mechanism === 'app-installer') {
    const [appInstallerMod, feedConfigMod, packageGatewaysMod] = await Promise.all([
      import('./app-installer-client'),
      import('./feed-config'),
      import('./package-update-gateways')
    ])

    return {
      electronUpdaterMod: null,
      appInstallerMod,
      storeMod: null,
      relaunchWaiterMod: null,
      feedConfigMod,
      packageGatewaysMod,
      externalMod: null
    }
  }

  if (mechanism === 'microsoft-store') {
    const [storeMod, relaunchWaiterMod, packageGatewaysMod] = await Promise.all([
      import('./store-client'),
      import('./relaunch-waiter'),
      import('./package-update-gateways')
    ])

    return {
      electronUpdaterMod: null,
      appInstallerMod: null,
      storeMod,
      relaunchWaiterMod,
      feedConfigMod: null,
      packageGatewaysMod,
      externalMod: null
    }
  }

  const externalMod = await import('./external')

  return {
    electronUpdaterMod: null,
    appInstallerMod: null,
    storeMod: null,
    relaunchWaiterMod: null,
    feedConfigMod: null,
    packageGatewaysMod: null,
    externalMod
  }
}
