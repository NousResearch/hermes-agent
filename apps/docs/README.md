# Hermes documentation app

The documentation app uses [Fumadocs](https://fumadocs.dev/) with the Next.js
App Router. English content lives in `content/en`. Simplified Chinese and
Japanese translations live in `content/zh-Hans` and `content/ja`. Public URLs
remain under `/docs/`, `/docs/zh-Hans/` and `/docs/ja/`.

This app has its own npm lockfile and is deliberately excluded from the root
product workspaces. Installing Hermes does not install the docs toolchain.

## Local development

Use Node.js 26 and npm 11.17 or later. Set `NEXT_PUBLIC_ALGOLIA_APP_ID` and
`NEXT_PUBLIC_ALGOLIA_SEARCH_KEY` in your environment or `apps/docs/.env.local`
before starting the server or building. Use a search-only key. Both values
are public in the browser and at `/docs/search-config.json`.

From the repository root, run:

```sh
cd apps/docs
npm ci
npm run dev -- --hostname 127.0.0.1 --port 3031
```

Open <http://127.0.0.1:3031/docs>. To test the production server, stop the
preview, run `npm run build`, then `npm start -- --port 3031`.

The server renders Markdown, `/docs/llms.txt`, `/docs/llms-full.txt` and the
`/docs/mcp` endpoint from the same Fumadocs source as the articles. The
standalone server does not publish the catalog feeds. Use the joined preview
to check Automation Blueprints and other features that read `/docs/api/`.

## Authoring

- Link between documents using relative `.md` or `.mdx` filenames, including
  fragments: `[Profiles](../user-guide/profiles.md)`. This keeps file links
  navigable on GitHub; the compiler resolves them to site routes. Legacy
  extensionless links also resolve relative to the source document, including
  directory index pages. The source link check rejects missing documents.
- Set `description` for an authored summary; otherwise the first prose paragraph
  supplies the page description. Use `seo_title` for an exact browser/social title
  without renaming the visible heading or sidebar. Do not add raw `<head>` blocks.
- Code-fence `title="filename"` captions and localized default callout labels
  are preserved by the compiler; explicit callout titles remain authored.
- Keep stable heading IDs with `## Heading [#stable-id]`, including in translated
  pages. Titled callouts use `:::tip[Title]` followed by their body and `:::`.
- Use ordinary Markdown unless a document needs JSX. Native HTML disclosures
  are supported without converting every file to MDX.
- The dynamic MDX compiler compiles bodies on demand. Register interactive
  components in `src/mdx-components.tsx` rather than importing them inside a
  document.
- Edit `meta.json` in the English content folders to change sidebar order.
  `scripts/generate-skill-docs.py` owns the generated skill folders.
  Translate section names in `src/lib/navigation-data.ts`.
- Untranslated documents fall back to English within each translated namespace.
  Section links use verified equivalents in `src/lib/fragment-translations.json`
  (Chinese) and `src/lib/fragment-translations.ja.json` (Japanese, whose headings
  keep the English ID);
  `null` retains the exact English section when the translation omits it. Do not
  invent translated anchors or remove fragments. Check every language version after changing a heading.
- Use `localizedHref` for Next links and `publicHref` for public assets.
  `src/lib/urls.ts` supplies the `/docs` prefix. Next has no `basePath`.

Generated skill pages and catalogs are rebuilt with:

```sh
uv run --with ruamel.yaml scripts/generate-skill-docs.py
```

## Python plugin SDK reference

From the repository root, regenerate the reference after changing a public
SDK declaration, a provider contract, or its docstring:

```sh
uv run --no-project --with griffelib==2.4.1 python -IB apps/docs/scripts/generate-sdk-docs.py
uv run --no-project --with griffelib==2.4.1 python -IB apps/docs/scripts/generate-sdk-docs.py --check
```

Add `--offline` after `uv run` to use a cached copy of Griffe. The generator
reads Python source without importing Hermes. It uses the modules listed in
`hermes_cli/data/plugin_api.json` and each module's `__all__` or public declarations.

The generator owns `content/en/developer-guide/plugins/sdk/`. Keep the tutorial
in `plugins/sdk-guide.md`. Run `--check` before regeneration to find missing,
stale, or obsolete files without writing anything. Review and remove obsolete
pages by hand.

## Checks

Run from `apps/docs`:

```sh
npm test
node scripts/check-source-links.mjs
uv run --with ruamel.yaml scripts/check_doc_links.py
npm run typecheck
```

CI also lints diagrams with `ascii-guard`. Use Mermaid fences or plain lists and
tables instead of ASCII box diagrams.

## Search verification

The search page, dialog and MCP `search` tool query `hermes-docs-fumadocs-v1`
with a locale filter. MCP includes the page title before the section heading.
Run `npm run search:sync -- --dry-run` to build the index without contacting
Algolia. Pull requests run this check. The pinned Pages site keeps its own DocSearch setup.

When a push to `main` changes `apps/docs/content/`, the **Deploy Site** workflow
runs `npm run search:sync -- --publish` in `publish-search`. It replaces the
index for every language using the latest `main`, even on a rerun. Set the
GitHub Actions variable `NEXT_PUBLIC_ALGOLIA_APP_ID` to the app ID used by the
site. Store `ALGOLIA_WRITE_KEY` as an Actions secret, separate from the public
search key. The job fails if either value is missing. Allow the writer to update
the index and its temporary copies (`hermes-docs-fumadocs-v1_tmp_*`).
After publication, search for a phrase from the changed article and open the result.

Run `node scripts/check-live-search.mjs` to check the deployed index, both
search interfaces and section links in English, Simplified Chinese and Japanese.
When the public URL serves the pinned Pages build, the monitor checks that
site's search page and DocSearch dialog instead. Set
`PLAYWRIGHT_DIR` to the directory with Playwright and Chromium. To check a
preview, set `DOCS_URL` to its `/docs` URL. Use `--no-browser` for API checks only.

## Publishing and compatibility

The Vercel project builds `apps/docs` with `npm run build:vercel`. The marketing
project owns `microfrontends.json`. For local routing tests, point
`VC_MICROFRONTENDS_CONFIG` to that file before building and starting the server.
The Vercel SDK sets the child asset prefix. Do not copy the parent configuration
into this repository.

The Pages workflow builds the rollback site from a pinned revision. It uses the
current checkout to generate and validate the feeds in `.cache/catalogs`.
Both copies in the Pages export must match those files before publication.
Keep the existing catalog and OAuth URLs available for released clients.

To check a local snapshot, place fresh copies of `skills-index.json` and `plugin-stars.json`
in `.cache/catalog-inputs` and run this command from `apps/docs`:

```sh
uv run --no-project --with ruamel.yaml node scripts/prepare-catalogs.mjs --input-dir .cache/catalog-inputs
```

It writes `.cache/catalogs` only when all feeds pass `scripts/validate-feeds.mjs`.
The index builder, deploy gate, feed check and freshness watchdog share
`scripts/ci/skills-index-policy.json`. Hermes refuses skills.sh and ClawHub completely, so the
index builder does not crawl them, and publication removes their rows from a reused snapshot
before generating any feeds, including the `skills-index.json` mirrored for clients.

`prepare-catalogs.mjs` validates the agent listings before extraction, then
checks the generated entries against the admitted names. It runs
`validate-feeds.mjs` before replacing `.cache/catalogs`. To check an existing
snapshot, run `node scripts/validate-feeds.mjs .cache/catalogs`. This checks
feed consistency, including plugin pins and artwork, but doesn’t compare the
snapshot to the source inventory. Use the preparation command for that.

For an [Agents Marketplace submission](../../agent-catalog/README.md), check
the source first, from the repository root:

```sh
uv run --no-project --with ruamel.yaml python scripts/validate_agent_catalog.py agent-catalog/
```

Keep the sibling `plugin-catalog/` for dependency checks. The agent extractor
produces `agents.json`, `agents-meta.json`, `agent-catalog.json` and bundled
artwork under `agent-art/`. Keep the whole validated directory together.
Feed validation checks consistency of the generated snapshot, not the contents
of a remote package. Don’t commit generated feeds or art. The
[copyable example](agent-marketplace-example/palette-notes/) is source
material, not a catalog entry.

`public/api` also contains machine-consumed catalogs. The repository retains
`website/static/api/model-catalog.json` for released clients whose fallback URL
uses that raw GitHub path. `scripts/build_model_catalog.py` writes both copies;
keep them byte-identical. The remaining `website/` path is a compatibility
artifact, not a second documentation app.
