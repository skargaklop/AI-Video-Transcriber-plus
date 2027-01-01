# Developer guide

The Windows launcher starts the FastAPI app in `backend/main.py`. `cli.py` and the web app both call `process_video_task`; their settings are loaded from the gitignored `settings.json`. The source registry normalizes results for single-source, multi-source, and merge workflows. Transcripts, task state, and export artifacts live under `temp/`. Summarization is a separate opt-in step.

```text
CLI or web/API -> process_video_task
                   |-- URL -> VideoProcessor -> platform captions or audio
                   |-- file -------------------------------> audio
                   |-- audio -> selected ASR engines -> timestamped segments
                   `-- optional merge -> transcript/task -> optional summary/export
```

- **Platform captions:** `VideoProcessor.fetch_subtitles` returns an empty result only when a successful probe finds no speech captions. Retrieval failures raise `SubtitleAcquisitionError` and remain distinguishable in task errors or source statuses. The web API stays anonymous; only local CLI jobs can read the yt-dlp auth and extractor options. Those settings are not returned by the settings API.
- **Groq:** `GroqURLTranscriber.transcribe_file` checks duration and splits oversized input with ffmpeg. Chunk uploads are sequential, temporary files are scoped to the call, and segment timestamps refer to the original recording. The legacy URL path keeps its direct request for known short audio; longer or unknown-duration audio uses the file path. `groq_chunk_duration_seconds` is a whole number from 1 to 1200, defaulting to 1140. Splitting does not change account quotas.
- **Errors:** `backend/errors.py` holds `TranscriptionError`, the user-facing failure type raised by the pipeline. Catch handlers stay narrow; the few deliberate broad handlers sit at process boundaries (task runner, SSE stream, startup) and carry a `# noqa: BLE001` comment saying why.

## Verification

Run `ruff==0.17.8` and `python -m pytest -q` from the checkout root. CI pins the same ruff version; `pyproject.toml` pins `target-version = "py310"` so fixes never assume a newer interpreter. The suite exercises real ffmpeg splitting with a simulated Groq response, timestamp offsets, long-URL routing, and the distinction between a failed subtitle probe and missing captions. For a live caption smoke test, use a known captioned URL and check that `python cli.py --quiet transcribe --url "<captioned URL>" --source platform --merge-mode system --merge-primary-source platform --format markdown --output temp/smoke-platform.md` exits successfully and writes caption text. Use an isolated checkout while a batch is running against the main checkout.
