---
title: Publishing a preview
description: Put an app Hermes built on the web for a chosen audience, release updates to the same link, and withdraw it.
---

# Publishing a preview

When the Desktop preview shows an HTML app or page, the **Publish** button above it puts that app on
the web through a publishing host plugin you have enabled. With none enabled, the dialog says so
and the app stays a private preview on your computer.

## Publishing into a site folder you already serve

Hermes includes one opt-in host, **Static site folder**, for a folder your own web server (nginx,
Caddy, a shared web root) already serves. It starts no server and uploads nowhere else. Enable it
and give it the folder and the address it is served at:

```bash
hermes plugins enable publish_host/static-site
hermes plugins config publish_host/static-site   # site_root (absolute folder) and site_url (http/https)
```

A plain web folder cannot tell viewers apart, so this host offers **Anyone with the link** only, and
its disclosure says so. Asking it for any other audience is refused before anything is copied.

Each publication becomes one subfolder with a stable link. A release is copied and checked beside
the live one, switched in a single step, then fetched from your site address; if the address does
not serve the new copy the switch is undone and the previous release keeps serving. Withdraw removes
the subfolder, and Hermes marks it withdrawn only once the address stops answering.

## Choosing who can open it

The dialog lists four audiences: **Only me**, **Named people**, **My organization** and **Anyone
with the link**. Each one names the installed hosts that enforce it. An audience no installed host
enforces cannot be chosen, and Hermes never swaps in a wider one: asking a public-only host for
named people is refused before anything is uploaded.

Before you publish, the dialog shows what leaves your computer: how many files, their size, the
folder they come from (the folder holding the page, since an app's assets sit beside it) and the
host they go to. Your home folder and the Hermes home are never uploaded.

After every release Hermes asks the host what it is actually serving. If the host reports a
different audience than the one you chose, the release is not accepted, and a new site is taken
down again at once.

## Updating and withdrawing

Once published, the dialog shows **Live** with the link, revision and audience. If you edit the
app afterwards it shows **Draft changes**: the link keeps serving the last released revision until
you choose **Release update to the same link**. A release that fails leaves the previous link and
revision as they were, and the dialog shows the error.

**Withdraw** asks the host to take the site down and then checks that the host no longer serves
it; until the host confirms, the app stays marked live. Withdrawing never deletes your files.
**Check status** reads the host's state again, so a site removed on the host shows as withdrawn.

Each preview's record lives in `publications.json` in the profile's Hermes home, per chat.

## For plugin authors

A host is a plugin that calls `ctx.register_publish_host(host)` with an
`agent.publish_host.PublishHost`: it lists the audiences it enforces, discloses where uploads go,
and implements `publish`, `status` and `withdraw`. Hermes owns the record, the audience checks and
the readbacks. See the [plugin public API](../../developer-guide/plugins/public-api.md).
