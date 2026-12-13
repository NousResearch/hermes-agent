#!/usr/bin/env node
import { existsSync, readFileSync, readdirSync } from 'node:fs';
import path from 'node:path';
import { isDeepStrictEqual } from 'node:util';
import { z } from 'zod';

const text = z.string().min(1);
const counts = z.record(text, z.int().nonnegative());
const timestamp = z.iso.datetime({ offset: true });
const tiers = ['official', 'verified', 'community'];
const feeds = {
  'skills.json': z.array(z.object({ name: text, category: text, source: text })),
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
    entries: z.array(z.object({ name: text, repo: text, sha: text })), removed: z.array(z.unknown()),
  }),
  'plugin-stars.json': z.object({ fetched_at: timestamp, stars: counts }),
  'automation-blueprints-index.json': z.array(z.object({ key: text, title: text, command: text, appUrl: text })).min(1),
  'model-catalog.json': z.object({
    providers: z.record(text, z.object({ models: z.array(z.object({ id: text })).min(1) })),
  }),
};
export const feedFiles = Object.keys(feeds);

function parseJson(input, schema) {
  try {
    return schema.safeParse(JSON.parse(input));
  } catch (error) {
    if (!(error instanceof SyntaxError)) throw error;
    return null;
  }
}

function readFeed(dir, name, fail) {
  const file = path.join(dir, name);
  if (!existsSync(file)) {
    fail(`api/${name} is missing. Run prepare-catalogs.mjs (extract-skills.py, extract-plugins.py and blueprints).`);
    return;
  }
  const input = readFileSync(file, 'utf8');
  const parsed = parseJson(input, feeds[name]);
  if (!parsed) return fail(`api/${name} is not valid JSON`);
  if (parsed.success) return parsed.data;
  const issue = parsed.error.issues[0];
  fail(`api/${name} ${issue.path.join('.')}: ${issue.message}`);
}

function tally(rows, key, initial = []) {
  const groups = Object.groupBy(rows, row => row[key]);
  return Object.fromEntries([...initial, ...Object.keys(groups)].map(name => [name, groups[name]?.length ?? 0]));
}

function checkSkills(dir, fail, preview) {
  const skills = readFeed(dir, 'skills.json', fail);
  const meta = readFeed(dir, 'skills-meta.json', fail);
  if (!skills || !meta) return;
  if (!skills.length && !preview?.allowEmptySkills()) fail('api/skills.json is empty (extract-skills.py)');
  if (meta.totalSkills !== skills.length || meta.localSkills + meta.externalSkills !== skills.length) {
    fail('api/skills-meta.json totalSkills or local/external counts disagree with skills.json');
  }
  if (!isDeepStrictEqual(meta.bySource, tally(skills, 'source'))) fail('api/skills-meta.json bySource disagrees with skills.json');
  if (preview && !existsSync(path.join(dir, 'skills-index.json'))) return;
  const index = readFeed(dir, 'skills-index.json', fail);
  if (!index) return;
  if (index.skill_count !== index.skills.length) fail('api/skills-index.json skill_count disagrees with skills');
  if (preview) return;
  validateIndex(index, meta, fail);
}

const indexEntry = z.object({ source: text, identifier: text });

function validateIndex(index, meta, fail) {
  if (index.skills.length < 1500) fail('skills-index.json contains fewer than 1500 skills');
  const invalid = index.skills.findIndex(entry => !indexEntry.safeParse(entry).success);
  if (invalid !== -1) fail(`skills-index.json entry ${invalid} lacks a source or identifier`);
  if (Date.now() - Date.parse(index.generated_at) > 26 * 3600000) fail('skills-index.json is older than 26 hours');
  const external = index.skills.filter(entry => entry.source.toLowerCase() !== 'official').length;
  if (meta.localSkills < 1 || !external || meta.externalSkills !== external || meta.indexSkillCount !== index.skill_count
      || meta.indexGeneratedAt !== index.generated_at) {
    fail('skills-meta.json does not describe local skills and this unified index');
  }
}

function checkPlugins(dir, fail, preview) {
  const plugins = readFeed(dir, 'plugins.json', fail);
  const meta = readFeed(dir, 'plugins-meta.json', fail);
  const raw = readFeed(dir, 'plugin-catalog.json', fail);
  if (!plugins) return;
  if (!plugins.length && !preview?.allowEmptyPlugins()) fail('api/plugins.json is empty (extract-plugins.py, plugin-catalog/)');
  if (!meta || !raw) return;
  if (plugins.length !== meta.total) fail('api/plugins-meta.json total disagrees with plugins.json');
  if (raw.removed.length !== meta.removedCount) fail('api/plugins-meta.json removedCount disagrees with plugin-catalog.json');
  if (!isDeepStrictEqual(meta.byTier, tally(plugins, 'tier', tiers))) fail('api/plugins-meta.json byTier disagrees with plugins.json');
  if (!isDeepStrictEqual(meta.byCategory, tally(plugins, 'category'))) fail('api/plugins-meta.json byCategory disagrees with plugins.json');
  const pins = new Map(raw.entries.map(entry => [entry.name, entry]));
  const seen = new Set();
  for (const { name, repo, sha } of plugins) {
    if (seen.has(name)) fail(`api/plugins.json has duplicate entries for ${name}`);
    const pin = pins.get(name);
    if (!pin || pin.repo.trim() !== repo || pin.sha.trim().toLowerCase() !== sha) {
      fail(`api/plugin-catalog.json is missing the matching raw catalog entry for '${name}'`);
    }
    seen.add(name);
  }
  if (preview) return;
  const stars = readFeed(dir, 'plugin-stars.json', fail);
  if (!Object.keys(stars.stars).length || meta.starsFetchedAt !== stars.fetched_at) {
    fail('plugin-stars.json is empty or disagrees with plugins-meta.json');
  }
}

export function checkFeeds(dir, fail, preview) {
  checkSkills(dir, fail, preview);
  checkPlugins(dir, fail, preview);
  readFeed(dir, 'automation-blueprints-index.json', fail);
  const catalog = readFeed(dir, 'model-catalog.json', fail);
  if (catalog && !Object.keys(catalog.providers).length) fail('api/model-catalog.json has no providers');
}

export function validateFeeds(dir) {
  for (const file of readdirSync(dir, { withFileTypes: true })) {
    if (!file.isFile() || !feedFiles.includes(file.name)) throw new Error(`Unexpected catalog file: ${file.name}`);
  }
  checkFeeds(dir, message => { throw new Error(message); });
}

if (import.meta.main) {
  if (process.argv.length !== 3) throw new Error('Usage: node validate-feeds.mjs <catalog-directory>');
  validateFeeds(process.argv[2]);
  console.log(`Validated ${feedFiles.length} catalog feeds in ${process.argv[2]}`);
}