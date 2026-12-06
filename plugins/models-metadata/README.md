# models-metadata for Hermes

A Hermes plugin that registers the `models_metadata` tool: it recognizes the models-metadata
grammar a `/models` response carries (`describedby` OCI descriptors) and validates a facts document
or a listing item against it. Keys outside the spec, wrong types and values outside an enum come
back as warnings. The tool never raises on the document and never fails the request: a host keeps
serving what it has.

## Install

    mkdir -p ~/.hermes/plugins/models-metadata
    cp -r . ~/.hermes/plugins/models-metadata/
    hermes plugins enable models-metadata

Then ask for it in chat ("check this /models item against the grammar") or call the tool directly.

## What it checks

- `action=validate_facts`: one facts document (JSON or a path to it), every section it carries.
- `action=validate_listing`: one listing item, or a `{data: [...]}` listing; only the `describedby`
  extension is checked, because a vendor's native members (`id`, `object`, `owned_by`, ...) are the
  vendor's own.
- `action=grammar`: the paths the grammar knows, optionally under one `section`.

`x-` members are always accepted. The grammar is `grammar.v0.paths.tsv`, generated from
`schemas/facts.v0.json`, `schemas/listing.v0.json` and the Arazzo sources by `scripts/grammar.sh`
in the models-metadata repository.
