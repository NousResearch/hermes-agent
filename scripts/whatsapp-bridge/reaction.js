import { callerGone } from './send_queue.js';

export function buildReactionPayload({ chatId, messageId, emoji, senderId, fromMe = false }) {
  const key = {
    remoteJid: chatId,
    id: messageId,
    fromMe: !!fromMe,
  };
  if (String(chatId || '').endsWith('@g.us') && senderId) {
    key.participant = senderId;
  }

  return {
    react: {
      text: emoji,
      key,
    },
  };
}

// The adapter waits 5 s for a reaction, 15 s for an edit and 30 s for a reply. The caller's
// deadline stays inside the first; the ceiling plus the 3 s reconnect delay stays inside the
// second, so after a prompt reconnect what is queued behind a stalled reaction still goes out.
export const REACTION_SEND_TIMEOUT_MS = 4000;
export const REACTION_CEILING_MS = 8000;

export function registerReactionRoute(app, {
  getSocket,
  getConnectionState,
  sendWithTimeout,
  trackReactionId,
  newMessageId,
}) {
  app.post('/react', async (req, res) => {
    if (!getSocket() || getConnectionState() !== 'connected') {
      return res.status(503).json({ error: 'Not connected' });
    }

    const { chatId, messageId, emoji, senderId, fromMe } = req.body;
    // Baileys uses an empty reaction text to remove the account's existing
    // reaction from the target message; reject only a missing field.
    if (!chatId || !messageId || emoji === undefined || emoji === null) {
      return res.status(400).json({ error: 'chatId, messageId, and emoji are required' });
    }

    try {
      const payload = buildReactionPayload({ chatId, messageId, emoji, senderId, fromMe });
      // Baileys returns our own reaction as a fromMe upsert, which would loop as a new turn.
      // The id is remembered before the send, so one that lands after the deadline is known too.
      const reactionId = newMessageId();
      trackReactionId(reactionId);
      await sendWithTimeout(chatId, payload, { messageId: reactionId }, {
        timeoutMs: REACTION_SEND_TIMEOUT_MS,
        ceilingMs: REACTION_CEILING_MS,
        signal: callerGone(res),
      });
      return res.json({ success: true });
    } catch (err) {
      return res.status(500).json({ error: err.message });
    }
  });
}
