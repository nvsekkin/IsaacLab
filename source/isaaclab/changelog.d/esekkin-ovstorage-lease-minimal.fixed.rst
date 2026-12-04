* Fixed unbounded temporary directory growth during asset localization by caching remote blobs with ``ovstorage`` ``ByteCache`` and binding localized USD filesystem views to process lifetimes.
