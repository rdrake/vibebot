# 0010: Draw memes in the plugin from a bundled catalogue

Decided 2026-10-13.

## Context

Memes came from a public web service with about 200 templates. Running that service ourselves needed about 142 MB of memory idle, more than the production server had free.

## Decision

`meme_render.py` draws captions with Pillow, which was already a dependency. The catalogue is `memes/templates.json` and one image per template, built by `scripts/build_meme_catalog.py` from memegen's layouts and imgflip's blank images. The text fitting is adapted from memegen (MIT). Only openly licensed fonts ship, so Impact is replaced.

Template images open one at a time, never all at once, to keep memory low.

## Consequences

- `@meme` works without a model call or a network request when the template is bundled.
- The images make up most of the repository's size.
