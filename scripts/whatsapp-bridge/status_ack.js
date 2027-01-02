/**
 * Ack WhatsApp's top-level <status> stanzas, which Baileys 7.0.0-rc13 never acks.
 *
 * WhatsApp now delivers contacts' status updates as a top-level <status> stanza instead of a
 * <message from="status@broadcast">. rc13 registers no `CB:status` handler, so the stanza is never
 * acked; while that ack is outstanding the server holds back the rest of the inbound queue, then
 * ends the stream ~50 min later with <stream:error><ack class="status"/></stream:error> and
 * redelivers the same status after the reconnect (WhiskeySockets/Baileys#2858, Hermes #162565).
 *
 * The ack is Baileys' own `sendMessageAck` (buildAckStanza: id, to=from, class=status, plus type,
 * participant and recipient when present). Status content is not decrypted or surfaced: the bridge
 * never forwards status updates to the agent.
 *
 * Remove this module once the pinned Baileys registers `CB:status` itself (7.0.1 does). Until then
 * the listener-count check makes it a no-op on such a release, so the stanza is never acked twice.
 */

export function installStatusAck(sock, { log = console.warn } = {}) {
  if (sock.ws.listenerCount('CB:status') > 0) return false;
  sock.ws.on('CB:status', (node) => {
    sock.sendMessageAck(node).catch((err) => log(`[bridge] failed to ack <status> stanza ${node?.attrs?.id || ''}: ${err?.message || err}`));
  });
  return true;
}
