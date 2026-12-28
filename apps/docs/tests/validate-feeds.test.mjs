import assert from 'node:assert/strict';
import test from 'node:test';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { retiredSkill, validateFeeds } from '../scripts/validate-feeds.mjs';
import { publicationIndex, readSkillsIndex } from '../scripts/prepare-catalogs.mjs';

const fetchedAt = new Date().toISOString();
// The published feed is a copy of this file, so the real list must satisfy the publishing gate.
const shippedRevocations = path.resolve(import.meta.dirname, '../../../hermes_cli/data/revoked-skills.json');
const plugins = [
  { name: 'alpha', repo: 'https://github.com/acme/alpha', sha: '0'.repeat(40), category: 'memory', tier: 'official' },
  { name: 'beta', repo: 'https://github.com/acme/beta', sha: '1'.repeat(40), category: 'tools', tier: 'community' },
];
const index = {
  skill_count: 1500,
  generated_at: fetchedAt,
  skills: Array.from({ length: 1500 }, (_, i) => ({ source: i ? 'official' : 'github', identifier: `skill-${i}` })),
};

test('reused indexes drop retired sources without refreshing timestamps or losing fields', () => {
  const removed = ['skills.sh', 'skills-sh', 'ClawHub'].map(source => ({ source, identifier: 'same' }));
  removed.push({ source: 'github', identifier: 'clawhub/example' });
  const skills = [...index.skills, ...removed];
  const snapshot = { ...index, skills, skill_count: skills.length, version: 1 };
  assert.deepEqual(publicationIndex(snapshot), { ...index, version: 1 });
  assert.throws(() => publicationIndex({ ...snapshot, skill_count: 1 }), /skill_count/);
});

test('readSkillsIndex accepts a UTF-8 BOM-prefixed snapshot matching validate_deploy_index.py', (t) => {
  const dir = mkdtempSync(path.join(tmpdir(), 'hermes-index-bom-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const file = path.join(dir, 'skills-index.json');
  writeFileSync(file, `\uFEFF${JSON.stringify(index)}`, 'utf8');
  assert.deepEqual(readSkillsIndex(file), index);
});

test('retiredSkill checks identifier and installIdentifier independently and matches client spellings', () => {
  assert.equal(retiredSkill({ source: 'github', identifier: 'clawhub/bad', installIdentifier: 'github/safe' }), true);
  assert.equal(retiredSkill({ source: 'github', identifier: 'skills-sh/o/r/s', installIdentifier: '' }), true);
  assert.equal(retiredSkill({ source: 'github', identifier: 'github/safe', installIdentifier: 'skils-sh/o/r/s' }), true);
  assert.equal(retiredSkill({ source: 'skils-sh', identifier: 'github/safe' }), true);
  assert.equal(retiredSkill({ source: 'skils.sh', identifier: 'github/safe' }), true);
  for (const ident of [
    'skils-sh/o/r/s',
    'skils.sh/o/r/s',
    '/skills-sh/o/r/s',
    '//clawhub/slug',
    '  /skils.sh/o/r/s ',
    '@owner/slug',
    '/@owner/slug',
    'http://skills.sh/o/r/s',
    'https://skills.sh/o/r/s',
    'http://www.skills.sh/o/r/s',
    'HTTPS://WWW.CLAWHUB.AI/owner/skills/slug',
    'https://clawhub.ai:443/slug?a=1',
    'https://skills.sh',
  ]) {
    assert.equal(retiredSkill({ source: 'github', identifier: ident }), true, ident);
  }
  for (const row of [
    { source: 'github', identifier: 'clawhub-adjacent/repo' },
    { source: 'github', identifier: 'https://evil-skills.sh/x' },
    { source: 'github', identifier: 'https://skills.sh.evil.com/x' },
    { source: 'github', identifier: 'https://sub.skills.sh/x' },
    { source: 'github', identifier: 'https://www.www.skills.sh/x' },
    { source: 'github', identifier: 'http://[' },
    { source: 'github', identifier: 'skills-sh/' },
    { source: 'github', identifier: 'clawhub' },
    {
      source: 'browse-sh',
      identifier: 'browse-sh/agentpowers.ai/search-skills-plugins-subagents-1at6ii',
      description: 'Search skills (native vs. external like ClawHub and skills.sh).',
    },
    null,
    'not-an-object',
  ]) {
    assert.equal(retiredSkill(row), false, JSON.stringify(row));
  }
});

const validFeeds = () => ({
  'skills.json': [
    { name: 'local', category: 'productivity', source: 'built-in' },
    { name: 'remote', category: 'devops', source: 'github' },
  ],
  'skills-meta.json': {
    totalSkills: 2, localSkills: 1, externalSkills: 1, bySource: { 'built-in': 1, github: 1 },
    indexSkillCount: 1500, indexGeneratedAt: fetchedAt,
  },
  'skills-index.json': index,
  'plugins.json': plugins,
  'plugins-meta.json': {
    total: 2, byTier: { official: 1, verified: 0, community: 1 }, byCategory: { memory: 1, tools: 1 },
    removedCount: 1, starsFetchedAt: fetchedAt,
  },
  'plugin-catalog.json': { source_commit: 'c'.repeat(40), entries: plugins.map(({ name, repo, sha }) => ({ name, repo, sha })), removed: [{ name: 'gone' }] },
  'plugin-stars.json': { fetched_at: fetchedAt, stars: { 'acme/alpha': 3 } },
  'automation-blueprints-index.json': [{ key: 'digest', title: 'Digest', command: '/jobs add digest', appUrl: 'hermes://x' }],
  'model-catalog.json': { version: 1, providers: { openrouter: { models: [{ id: 'org/model' }] } } },
  'revoked-skills.json': JSON.parse(readFileSync(shippedRevocations, 'utf8')),
});

const stale = new Date(Date.now() - 27 * 3600000).toISOString();
const corruptions = {
  'a retired source in the raw index': (f) => {
    const skills = [{ ...index.skills[0], source: 'skills-sh' }, ...index.skills.slice(1)];
    f['skills-index.json'] = { ...index, skills };
  },
  'a retired source in the derived feed': (f) => {
    f['skills.json'][1].source = 'ClawHub';
    f['skills-meta.json'].bySource = { 'built-in': 1, ClawHub: 1 };
  },
  'a retired identifier in the derived feed alongside a safe installIdentifier': (f) => {
    f['skills.json'][1].identifier = 'clawhub/bad';
    f['skills.json'][1].installIdentifier = 'github/safe';
  },
  'a retired installIdentifier in the derived feed alongside a safe identifier': (f) => {
    f['skills.json'][1].identifier = 'github/safe';
    f['skills.json'][1].installIdentifier = 'https://www.skills.sh/o/r/s';
  },
  'a retired identifier hidden behind a safe installIdentifier in the raw index': (f) => {
    const bad = { source: 'github', identifier: '@owner/slug', installIdentifier: 'github/safe' };
    f['skills-index.json'] = { ...index, skills: [bad, ...index.skills.slice(1)] };
  },
  'a missing feed': (f) => { delete f['plugins.json']; },
  'an unexpected file': (f) => { f['notes.json'] = {}; },
  'invalid JSON': () => ({ 'skills.json': '[{' }),
  'no local skills': (f) => {
    f['skills.json'] = f['skills.json'].slice(1);
    Object.assign(f['skills-meta.json'], { totalSkills: 1, localSkills: 0, bySource: { github: 1 } });
  },
  'no plugins': (f) => {
    f['plugins.json'] = [];
    Object.assign(f['plugins-meta.json'], { total: 0, byTier: { official: 0, verified: 0, community: 0 }, byCategory: {} });
  },
  'skill totals that disagree': (f) => { f['skills-meta.json'].totalSkills = 3; },
  'skill sources that disagree': (f) => { f['skills-meta.json'].bySource = { 'built-in': 2 }; },
  'an undersized index': (f) => {
    f['skills-index.json'] = { ...index, skill_count: 1499, skills: index.skills.slice(0, 1499) };
    f['skills-meta.json'].indexSkillCount = 1499;
  },
  'a stale index': (f) => {
    f['skills-index.json'] = { ...index, generated_at: stale };
    f['skills-meta.json'].indexGeneratedAt = stale;
  },
  'plugin totals that disagree': (f) => { f['plugins-meta.json'].total = 3; },
  'plugin tiers that disagree': (f) => { f['plugins-meta.json'].byTier.verified = 1; },
  'a removed count that disagrees': (f) => { f['plugins-meta.json'].removedCount = 0; },
  'a catalog built from something other than a commit': (f) => { f['plugin-catalog.json'].source_commit = 'main'; },
  'a plugin without its pinned catalog entry': (f) => { f['plugin-catalog.json'].entries[0].sha = 'f'.repeat(40); },
  'empty star counts': (f) => { f['plugin-stars.json'].stars = {}; },
  'star counts from another probe': (f) => { f['plugin-stars.json'].fetched_at = stale; },
  'no blueprints': (f) => { f['automation-blueprints-index.json'] = []; },
  'a future model catalog': (f) => { f['model-catalog.json'].version = 2; },
  'a provider without models': (f) => { f['model-catalog.json'].providers.openrouter.models = []; },
  'an empty revoked list': (f) => { f['revoked-skills.json'].revoked = []; },
  'a revoked entry matched by name only': (f) => { f['revoked-skills.json'].revoked = [{ name: 'x', reason: 'r', date: '2026-12-23' }]; },
  'a revoked entry without a reason': (f) => { f['revoked-skills.json'].revoked = [{ repo: 'a/b', date: '2026-12-23' }]; },
  'a revoked entry whose action is not text': (f) => { f['revoked-skills.json'].revoked[0].action = ['x']; },
  'a revoked entry with a full-length hash': (f) => {
    f['revoked-skills.json'].revoked = [{ hash: `sha256:${'a'.repeat(64)}`, reason: 'r', date: '2026-12-23' }];
  },
};

function writeFeeds(t, mutate = () => {}) {
  const dir = mkdtempSync(path.join(tmpdir(), 'hermes-feeds-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const feeds = validFeeds();
  const raw = mutate(feeds) ?? {};
  for (const [name, value] of Object.entries(feeds)) writeFileSync(path.join(dir, name), raw[name] ?? JSON.stringify(value));
  return dir;
}

test('validateFeeds accepts a consistent feed set and rejects each inconsistency', async (t) => {
  validateFeeds(writeFeeds(t));
  for (const [label, mutate] of Object.entries(corruptions)) {
    await t.test(label, (t) => assert.throws(() => validateFeeds(writeFeeds(t, mutate))));
  }
});
