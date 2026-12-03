import { host, PetAvatarPicker, useValue } from '@hermes/plugin-sdk'

import { useBots } from './i18n'

export function PetTab({ image, onImage }: { image: null | string; onImage: (image: null | string) => void }) {
  const { avatar } = useBots()
  const connectionId = useValue(host.state.connectionId) ?? 'local'
  const profile = useValue(host.state.profile)

  return (
    <PetAvatarPicker
      image={image}
      intro={avatar.pickPet}
      key={JSON.stringify([connectionId, profile])}
      onImage={onImage}
      onLoadError={() => host.notify({ kind: 'error', message: avatar.petLoadFailed })}
      removeLabel={avatar.removeBackToShape}
      request={host.request}
      scope={[connectionId, profile]}
    />
  )
}
