#!/usr/bin/env node
import { execFileSync } from 'node:child_process';
import { copyFileSync, existsSync, mkdirSync, mkdtempSync, readFileSync, renameSync, rmSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { parseArgs } from 'node:util';
import { feedFiles, validateFeeds } from './validate-feeds.mjs';

const docs = resolve(import.meta.dirname, '..');
const api = join(docs, 'public/api');
const cache = join(docs, '.cache');
const catalogs = join(cache, 'catalogs');

function extract(input, dir) {
  for (const file of ['skills-index.json', 'plugin-stars.json']) {
    copyFileSync(join(input, file), join(dir, file));
  }
  copyFileSync(join(api, 'model-catalog.json'), join(dir, 'model-catalog.json'));
  copyFileSync(join(docs, '../../hermes_cli/data/revoked-skills.json'), join(dir, 'revoked-skills.json'));
  for (const script of ['extract-skills.py', 'extract-plugins.py', 'extract-automation-blueprints.py']) {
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
    extract(input, dir);
    validateFeeds(dir);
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