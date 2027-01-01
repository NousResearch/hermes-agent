#!/usr/bin/env node
import { execFileSync } from 'node:child_process';
import { copyFileSync, existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, renameSync, rmSync, writeFileSync } from 'node:fs';
import { basename, join, resolve } from 'node:path';
import { parseArgs } from 'node:util';
import { feedFiles, retiredSkill, validateFeeds } from './validate-feeds.mjs';

const docs = resolve(import.meta.dirname, '..');
const api = join(docs, 'public/api');
const cache = join(docs, '.cache');
const catalogs = join(cache, 'catalogs');

// The standalone extractor tolerates bad listings. Publication must admit every
// listing against the sibling plugin catalog and account for each one in the output.
function admitAgents() {
  const root = resolve(docs, '../..');
  execFileSync('python3', ['scripts/validate_agent_catalog.py', 'agent-catalog/'], { cwd: root, stdio: 'inherit' });
  return readdirSync(join(root, 'agent-catalog'))
    .filter(file => file.endsWith('.yaml') && file !== 'removed.yaml')
    .map(file => basename(file, '.yaml'));
}

export function readSkillsIndex(file) {
  return JSON.parse(readFileSync(file, 'utf8').replace(/^\uFEFF/, ''));
}

// A deploy can reuse an artifact or the live index from before a source was
// retired. Filter the staged raw feed too: the CLI and assets mirror consume it.
export function publicationIndex(index) {
  if (!Array.isArray(index.skills) || index.skill_count !== index.skills.length) {
    throw new Error('skills-index.json skill_count disagrees with skills');
  }
  const skills = index.skills.filter(row => !retiredSkill(row));
  return { ...index, skills, skill_count: skills.length };
}

function extract(input, dir) {
  const index = readSkillsIndex(join(input, 'skills-index.json'));
  writeFileSync(join(dir, 'skills-index.json'), JSON.stringify(publicationIndex(index)));
  copyFileSync(join(input, 'plugin-stars.json'), join(dir, 'plugin-stars.json'));
  copyFileSync(join(api, 'model-catalog.json'), join(dir, 'model-catalog.json'));
  copyFileSync(join(docs, '../../hermes_cli/data/revoked-skills.json'), join(dir, 'revoked-skills.json'));
  for (const script of ['extract-skills.py', 'extract-plugins.py', 'extract-agents.py', 'extract-automation-blueprints.py']) {
    execFileSync('python3', [join(import.meta.dirname, script), '--output-dir', dir], { stdio: 'inherit' });
  }
}

if (import.meta.main) {
  const { values } = parseArgs({ options: { 'input-dir': { type: 'string' } } });
  const input = values['input-dir'];
  if (!input) throw new Error('Usage: node prepare-catalogs.mjs --input-dir <skills-index artifact directory>');
  mkdirSync(cache, { recursive: true });
  const dir = mkdtempSync(join(cache, 'catalogs-'));
  try {
    const admitted = admitAgents();
    extract(input, dir);
    validateFeeds(dir, admitted);
    const fallback = join(docs, '../../website/static/api/model-catalog.json');
    if (!readFileSync(join(dir, 'model-catalog.json')).equals(readFileSync(fallback))) {
      throw new Error('model-catalog.json differs from its raw fallback');
    }
    const previous = `${dir}-previous`;
    if (existsSync(catalogs)) renameSync(catalogs, previous);
    try {
      renameSync(dir, catalogs);
    } catch (error) {
      if (existsSync(previous)) renameSync(previous, catalogs);
      throw error;
    }
    rmSync(previous, { recursive: true, force: true });
    console.log(`Prepared ${feedFiles.length} validated feeds in ${catalogs}`);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
}
