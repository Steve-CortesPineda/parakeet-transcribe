# Avanti-internal usage notes

These notes are specific to the Avanti pipeline and not relevant to general users.

## Where it plugs in

- **YouTube scripts** (Watch Alex / Grimline / Delisted): transcribe source videos → research feedstock
- **Captions**: upload the `.srt` (watch-time + accessibility + SEO)
- **Long → Shorts**: search the transcript/JSON timestamps for high-retention beats
- **AVA voice-input**: dictate → `pk` → text into the brain
- **Markets**: transcribe Fed pressers / earnings calls into the brain (TRADEEX / market-pulse)

Registered as brain procedure `transcribe-audio-local-parakeet` (domain: youtube).
