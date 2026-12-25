/** The attributes a chat surface carries so inserts and pinned destinations can
 *  find its composer. `conversationId` is the stored session on the surface. */
export const composerSurfaceAttributes = (target: string, surfaceId: null | string, conversationId: null | string) => ({
  'data-composer-conversation': conversationId || undefined,
  'data-composer-surface-id': surfaceId,
  'data-composer-target': target
})
