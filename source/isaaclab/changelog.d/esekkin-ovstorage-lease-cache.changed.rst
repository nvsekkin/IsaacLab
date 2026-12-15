* **Breaking:** Changed USD composition to use the host's OpenUSD resolver. Bind the OVStorage USD resolver for
  remote stages and pass original identifiers to OpenUSD. :func:`~isaaclab.utils.assets.retrieve_file_path`
  retrieves a single file without downloading dependencies or rewriting layers.
* **Breaking:** Changed default remote file retrieval to borrow a read-only file until worker or process exit.
  Use ``download_dir`` for persistent, writable copies. Existing borrows remain valid across forced refreshes.
* **Breaking:** Changed fresh file lookups to respect remote deletions. Only revisions validated with a strong ETag
  are available from the cache during an outage.
* Changed remote access in workers forked after OVStorage starts to raise ``RuntimeError`` instead of hanging.
  Start workers before the first remote access, or use ``spawn`` or a clean ``forkserver``.
