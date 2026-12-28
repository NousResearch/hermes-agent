#!/usr/bin/env node
import { existsSync, readFileSync, readdirSync } from 'node:fs';
import path from 'node:path';
import { isDeepStrictEqual } from 'node:util';
import { z } from 'zod';

import policy from '../../../scripts/ci/skills-index-policy.json' with { type: 'json' };

const text = z.string().min(1);
const counts = z.record(text, z.int().nonnegative());
const timestamp = z.iso.datetime({ offset: true });
const tiers = ['official', 'verified', 'community'];
const feeds = {
  'skills.json': z.array(z.object({
    name: text,
    category: text,
    source: text,
    identifier: z.unknown().optional(),
    installIdentifier: z.unknown().optional(),
  })),
  'skills-meta.json': z.object({
    totalSkills: z.int(), localSkills: z.int(), externalSkills: z.int(), bySource: counts,
    indexSkillCount: z.int().optional(), indexGeneratedAt: z.string().optional(),
  }),
  'skills-index.json': z.object({ skill_count: z.int(), generated_at: timestamp, skills: z.array(z.unknown()) }),
  'plugins.json': z.array(z.object({ name: text, repo: text, sha: text, category: text, tier: z.enum(tiers) })),
  'plugins-meta.json': z.object({
    total: z.int(), byTier: counts, byCategory: counts, removedCount: z.int(),
    starsFetchedAt: timestamp.nullish(),
  }),
  'plugin-catalog.json': z.object({
    source_commit: z.string().regex(/^[0-9a-f]{40}$/).nullish(),
    entries: z.array(z.object({ name: text, repo: text, sha: text })), removed: z.array(z.unknown()),
  }),
  'plugin-stars.json': z.object({ fetched_at: timestamp, stars: counts }),
  'automation-blueprints-index.json': z.array(z.object({ key: text, title: text, command: text, appUrl: text })).min(1),
  'model-catalog.json': z.object({
    version: z.literal(1),
    providers: z.record(text, z.object({ models: z.array(z.object({ id: z.string().trim().min(1) })).min(1) })),
  }),
  // Clients refuse to load what this lists, so an entry they would skip must not publish.
  'revoked-skills.json': z.object({
    revoked: z.array(z.strictObject({
      repo: z.string().regex(/^[A-Za-z0-9][A-Za-z0-9-]*\/[A-Za-z0-9._-]+$/).optional(),
      hash: z.string().regex(/^sha256:[0-9a-f]{16}$/).optional(),
      reason: text, action: text.optional(), date: z.iso.date(),
    }).refine(entry => entry.repo || entry.hash, 'needs a repo or a hash')).min(1),
  }),
};
export const feedFiles = Object.keys(feeds);

function readFeed(dir, name) {
  const file = path.join(dir, name);
  if (!existsSync(file)) {
    throw new Error(`api/${name} is missing. Run prepare-catalogs.mjs (extract-skills.py, extract-plugins.py and blueprints).`);
  }
  const input = readFileSync(file, 'utf8');
  try {
    const parsed = feeds[name].safeParse(JSON.parse(input));
    if (parsed.success) return parsed.data;
    const issue = parsed.error.issues[0];
    throw new Error(`api/${name} ${issue.path.join('.')}: ${issue.message}`);
  } catch (error) {
    if (error instanceof SyntaxError) throw new Error(`api/${name} is not valid JSON`, { cause: error });
    throw error;
  }
}

function tally(rows, key, initial = []) {
  const groups = Object.groupBy(rows, row => row[key]);
  return Object.fromEntries([...initial, ...Object.keys(groups)].map(name => [name, groups[name]?.length ?? 0]));
}

const retiredSources = new Set(policy.retiredSources.map(source => source.trim().toLowerCase()));
const retiredHosts = new Set(policy.retiredHosts.map(host => host.trim().toLowerCase()));

function isRetiredSource(value) {
  return typeof value === 'string' && retiredSources.has(value.trim().toLowerCase());
}

function isRetiredIdentifier(value) {
  if (typeof value !== 'string') return false;
  const text = value.replace(/^[/ \t\r\n]+|[/ \t\r\n]+$/g, '');
  if (!text) return false;
  if (text.startsWith('@')) return true;
  const lowered = text.toLowerCase();
  if (lowered.startsWith('http://') || lowered.startsWith('https://')) {
    try {
      const host = new URL(text).hostname.toLowerCase().replace(/^www\./, '');
      return retiredHosts.has(host);
    } catch {
      return false;
    }
  }
  const slash = lowered.indexOf('/');
  return slash !== -1 && retiredSources.has(lowered.slice(0, slash).trim());
}

export function retiredSkill(row) {
  if (!row || typeof row !== 'object') return false;
  return isRetiredSource(row.source)
    || isRetiredIdentifier(row.identifier)
    || isRetiredIdentifier(row.installIdentifier);
}

function checkSkills(dir) {
  const skills = readFeed(dir, 'skills.json');
  if (skills.some(retiredSkill)) throw new Error('skills.json contains a retired registry');
  const meta = readFeed(dir, 'skills-meta.json');
  if (meta.totalSkills !== skills.length || meta.localSkills + meta.externalSkills !== skills.length) {
    throw new Error('api/skills-meta.json totalSkills or local/external counts disagree with skills.json');
  }
  if (!isDeepStrictEqual(meta.bySource, tally(skills, 'source'))) throw new Error('api/skills-meta.json bySource disagrees with skills.json');
  const index = readFeed(dir, 'skills-index.json');
  if (index.skill_count !== index.skills.length) throw new Error('api/skills-index.json skill_count disagrees with skills');
  validateIndex(index, meta);
}

const indexEntry = z.object({ source: text, identifier: text });

function validateIndex(index, meta) {
  if (index.skills.some(retiredSkill)) throw new Error('skills-index.json contains a retired registry');
  if (index.skills.length < policy.minTotal) throw new Error(`skills-index.json contains fewer than ${policy.minTotal} skills`);
  const invalid = index.skills.findIndex(entry => !indexEntry.safeParse(entry).success);
  if (invalid !== -1) throw new Error(`skills-index.json entry ${invalid} lacks a source or identifier`);
  if (Date.now() - Date.parse(index.generated_at) > 26 * 3600000) throw new Error('skills-index.json is older than 26 hours');
  const external = index.skills.filter(entry => entry.source.toLowerCase() !== 'official').length;
  if (meta.localSkills < 1 || !external || meta.externalSkills !== external || meta.indexSkillCount !== index.skill_count
      || meta.indexGeneratedAt !== index.generated_at) {
    throw new Error('skills-meta.json does not describe local skills and this unified index');
  }
}

function checkPlugins(dir) {
  const plugins = readFeed(dir, 'plugins.json');
  const meta = readFeed(dir, 'plugins-meta.json');
  const raw = readFeed(dir, 'plugin-catalog.json');
  if (!plugins.length) throw new Error('api/plugins.json is empty (extract-plugins.py, plugin-catalog/)');
  if (plugins.length !== meta.total) throw new Error('api/plugins-meta.json total disagrees with plugins.json');
  if (raw.removed.length !== meta.removedCount) throw new Error('api/plugins-meta.json removedCount disagrees with plugin-catalog.json');
  if (!isDeepStrictEqual(meta.byTier, tally(plugins, 'tier', tiers))) throw new Error('api/plugins-meta.json byTier disagrees with plugins.json');
  if (!isDeepStrictEqual(meta.byCategory, tally(plugins, 'category'))) throw new Error('api/plugins-meta.json byCategory disagrees with plugins.json');
  const pins = new Map(raw.entries.map(entry => [entry.name, entry]));
  const seen = new Set();
  for (const { name, repo, sha } of plugins) {
    if (seen.has(name)) throw new Error(`api/plugins.json has duplicate entries for ${name}`);
    const pin = pins.get(name);
    if (!pin || pin.repo.trim() !== repo || pin.sha.trim().toLowerCase() !== sha) {
      throw new Error(`api/plugin-catalog.json is missing the matching raw catalog entry for '${name}'`);
    }
    seen.add(name);
  }
  const stars = readFeed(dir, 'plugin-stars.json');
  if (!Object.keys(stars.stars).length || meta.starsFetchedAt !== stars.fetched_at) {
    throw new Error('plugin-stars.json is empty or disagrees with plugins-meta.json');
  }
}

export function validateFeeds(dir) {
  for (const file of readdirSync(dir, { withFileTypes: true })) {
    if (!file.isFile() || !feedFiles.includes(file.name)) throw new Error(`Unexpected catalog file: ${file.name}`);
  }
  checkSkills(dir);
  checkPlugins(dir);
  readFeed(dir, 'automation-blueprints-index.json');
  readFeed(dir, 'revoked-skills.json');
  const catalog = readFeed(dir, 'model-catalog.json');
  if (!Object.keys(catalog.providers).length) throw new Error('api/model-catalog.json has no providers');
}

if (import.meta.main) {
  if (process.argv.length !== 3) throw new Error('Usage: node validate-feeds.mjs <catalog-directory>');
  validateFeeds(process.argv[2]);
  console.log(`Validated ${feedFiles.length} catalog feeds in ${process.argv[2]}`);
}