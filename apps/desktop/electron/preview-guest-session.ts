import type { Session } from 'electron'

import { installPreviewDownloadReview } from './preview-downloads'
import { installPreviewFileScope } from './preview-file-scope'

/** What every preview-family partition session gets once its first guest attaches: the file://
 *  gate (preview-file-scope.ts) and the download review (preview-downloads.ts). */
export function installPreviewGuestSession(session: Session): Session {
  return installPreviewDownloadReview(installPreviewFileScope(session))
}
