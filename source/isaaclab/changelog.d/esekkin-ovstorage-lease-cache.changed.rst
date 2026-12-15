* **Breaking:** Changed :func:`~isaaclab.utils.assets.retrieve_file_path` to borrow remote files until process or
  worker exit. Do not modify borrowed files. Use ``download_dir`` for persistent, writable copies or
  :func:`~isaaclab.utils.assets.lease_file_path` to release files after the last reader finishes.
* **Breaking:** Changed fresh lookups to respect remote deletions. Prior borrows stay valid and are reused unless
  ``force_download=True``. During an outage, the cache can serve the last validated revision.
* Changed remote asset access in workers forked after OVStorage starts to raise ``RuntimeError`` instead of hanging.
  Start workers before the first remote access, or use ``spawn`` or a clean ``forkserver``.
* **Breaking:** Changed remote files that the server reports without a strong ETag to be downloaded again in each
  process and to be unavailable while the server cannot be reached, because the asset cache keeps only files with a
  strong ETag. Pass a ``download_dir`` to keep copies of them.
* Changed :func:`~isaaclab.utils.assets.retrieve_file_path` with a ``download_dir`` to keep a saved copy while its
  contents match the server's version, without the ``.isaaclab-cache.json`` file recorded beside it, and to overwrite
  it when ``force_download`` is set.
* Changed USD exports to reference the source of files lent by :func:`~isaaclab.utils.assets.retrieve_file_path`, which
  are removed when the process exits.
