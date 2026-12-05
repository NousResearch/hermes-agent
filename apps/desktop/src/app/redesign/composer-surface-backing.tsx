import './portal-composer.css'
import './composer-height-handle.css'

import { composerInputBacking } from '@/components/chat/composer-dock'
import { usePortalShell } from '@/store/shell-variant'

import { ComposerHeightHandle } from './composer-height-handle'

interface ComposerSurfaceBackingProps {
  guidedChat?: boolean
  poppedOut?: boolean
}

/** The card's backing paint plus the prompt-height grip (an interactive splitter with its own frame
 *  and resize work). The grip decides for itself where it applies, so ChatBar only passes
 *  `poppedOut` through. */
export function ComposerSurfaceBacking({ guidedChat = false, poppedOut = false }: ComposerSurfaceBackingProps) {
  const portal = usePortalShell()

  return (
    <>
      {portal && !guidedChat && <span aria-hidden className="portal-composer-edge" />}
      <div aria-hidden className={composerInputBacking} />
      <ComposerHeightHandle poppedOut={poppedOut} />
    </>
  )
}
