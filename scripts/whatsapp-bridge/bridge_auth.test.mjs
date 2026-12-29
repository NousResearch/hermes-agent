import test from 'node:test';
import assert from 'node:assert/strict';

import { bridgeAuthProof } from './bridge_auth.js';

test('health proof is bound to both the secret and challenge', () => {
  const proof = bridgeAuthProof('correct-secret', 'challenge-a');

  assert.match(proof, /^[0-9a-f]{64}$/);
  assert.notEqual(proof, bridgeAuthProof('correct-secret', 'challenge-b'));
  assert.notEqual(proof, bridgeAuthProof('wrong-secret', 'challenge-a'));
});
