# Local reference-image store

TrueLens uses `data/reference_images.json` as an optional, reviewed local
reference collection. It is not an internet-wide reverse-image search.

Add only an image that is legally accessible and whose source URL and publisher
have been reviewed:

```powershell
.\.venv\Scripts\python.exe tools\reference_store.py path\to\image.jpg `
  --source-url "https://publisher.example/article" `
  --publisher "Publisher name" `
  --verification-status "SOURCE_REVIEWED" `
  --context '{"caption":"Published caption"}'
```

`TRUELENS_REFERENCE_STORE` may point to another JSON store. A record in this
store establishes only that a candidate resembles a reviewed reference. It does
not establish that the candidate is authentic or used in the correct context.

## External visual-retrieval feasibility

Phase 2 does not perform an internet-wide reverse-image search. The available
text-search providers do not accept image bytes and therefore cannot supply
visual matches. A production integration would need a separately licensed
image-search API with documented retention and privacy terms, stable source
URLs, and permission to submit analyzed media. No such provider or credentials
are configured in this workspace, so attempting or simulating external matches
would not produce reviewable evidence.

The bounded fallback uses reviewed local images: exact SHA-256 is checked first,
pHash and dHash identify near-duplicate candidates, and ORB matches require
RANSAC geometric verification. Results establish visual linkage only. An empty
store is `NOT_CHECKED`, not `NO_MATCH`, and contributes no verdict evidence.
