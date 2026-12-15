* Added :func:`~isaaclab.utils.assets.lease_file_path` for scoped file reads backed by native OVStorage delegates.
* Added an OVStorage byte cache for file readers with a 10 GiB eviction target. Set ``XDG_CACHE_HOME`` to local
  storage when the home directory is on a network filesystem.
