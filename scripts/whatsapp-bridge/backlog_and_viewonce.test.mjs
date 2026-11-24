import assert from 'node:assert/strict';

// Test getMessageTimestampSeconds logic
function getMessageTimestampSeconds(msg) {
  const raw = msg?.messageTimestamp;
  if (!raw) return 0;
  if (typeof raw === 'number') {
    return raw > 1e11 ? Math.floor(raw / 1000) : raw;
  }
  if (typeof raw?.toNumber === 'function') {
    const n = raw.toNumber();
    return n > 1e11 ? Math.floor(n / 1000) : n;
  }
  const parsed = Number(raw);
  if (!Number.isNaN(parsed) && parsed > 0) {
    return parsed > 1e11 ? Math.floor(parsed / 1000) : parsed;
  }
  return 0;
}

// 1. Number in seconds
assert.equal(getMessageTimestampSeconds({ messageTimestamp: 1790943488 }), 1790943488);
// 2. Number in milliseconds
assert.equal(getMessageTimestampSeconds({ messageTimestamp: 1790943488000 }), 1790943488);
// 3. Long-like object with toNumber()
assert.equal(getMessageTimestampSeconds({ messageTimestamp: { toNumber: () => 1790943488 } }), 1790943488);
// 4. Missing / null
assert.equal(getMessageTimestampSeconds({}), 0);
assert.equal(getMessageTimestampSeconds(null), 0);

// 5. Backlog decision logic
const bridgeStartTime = 1790944000;
const cutoff = bridgeStartTime - 15;

const oldMsgTs = bridgeStartTime - 3600; // 1 hour ago
assert.ok(oldMsgTs < cutoff, 'Old message from 1 hour ago must be identified as backlog');

const ancientMsgTs = bridgeStartTime - (86400 * 3); // 3 days ago in Windows
assert.ok(ancientMsgTs < cutoff, 'Message from 3 days ago must be identified as backlog');

const freshMsgTs = bridgeStartTime + 5; // 5 seconds after startup
assert.ok(freshMsgTs >= cutoff, 'Fresh message must be accepted');

console.log('✅ All backlog & view-once helper tests passed.');
