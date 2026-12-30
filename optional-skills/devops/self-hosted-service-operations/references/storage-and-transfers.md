# Storage transfers and integrity

## Before transfer

Verify the actual mount/filesystem, destination, naming/collision behavior, available space, and authorization to remove the source. Record source byte size and a checksum when content equality is required. Across filesystems, a move is copy-plus-delete; estimate duration from measured throughput and the actual job timeout, not an old speed estimate.

## Copy and verify

For large transfers, use an available durable/supervised process interface and retain its job identity, logs, and terminal exit state. A typical resumable copy is `rsync -avh --partial SOURCE DEST/`; verify installed tool behavior and source/destination trailing-slash semantics first. Inspect conflicts before resuming so partial destinations are not overwritten unexpectedly.

Prefer copy → verify destination → authorized source removal when integrity matters. Automatic source deletion after copy does not provide an independent checksum gate. Poll to terminal success; a plausible partial filename or size is not completion. Compare destination size and required checksum. For media, readability/duration checks are useful but weaker than hashes. Re-stat after network filesystem attribute caches settle before diagnosing truncation.

## Cleanup and reporting

Verify the exact destination, source state, and absence of the owned transfer process. Check scoped scratch/partial/merge files using a unique stem. Do not use generic process-name matching or broaden cleanup to unrelated files. Report the exact integrity level verified and any remaining copies; do not claim all copies are gone based on one directory listing.

Preserve existing library naming and taxonomy. Moving a file does not authorize transcoding or normalization.

## Upstream references

- [rsync manual](https://rsync.samba.org/ftp/rsync/rsync.1.html)
- [GNU Coreutils `mv`](https://www.gnu.org/software/coreutils/manual/html_node/mv-invocation.html)
