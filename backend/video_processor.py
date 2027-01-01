import json
import logging
import os
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any

import yt_dlp
from errors import TranscriptionError
from settings import load_settings

logger = logging.getLogger(__name__)

SUBTITLE_LANGUAGE_PRIORITY = ["en", "en-orig", "zh-Hans", "zh-Hant", "zh", "ru", "ja", "ko", "fr", "de", "es"]
WORD_RE = re.compile(r"\S+")


def ensure_ffmpeg_binary() -> str:
    ffmpeg_path = shutil.which("ffmpeg")
    if ffmpeg_path:
        return ffmpeg_path

    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, OSError, RuntimeError) as exc:
        logger.debug(f"imageio-ffmpeg is not usable: {exc}")

    subprocess.run(
        [sys.executable, "-m", "pip", "install", "imageio-ffmpeg>=0.5.1"],
        check=True,
        capture_output=True,
        text=True,
    )
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def probe_duration_with_ffmpeg(audio_file: str, ffmpeg_path: str) -> float:
    try:
        proc = subprocess.run(
            [ffmpeg_path, "-hide_banner", "-i", audio_file],
            check=False,
            capture_output=True,
            text=True,
        )
        output = f"{proc.stdout}\n{proc.stderr}"
        match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", output)
        if not match:
            return 0.0
        hours = int(match.group(1))
        minutes = int(match.group(2))
        seconds = float(match.group(3))
        return hours * 3600 + minutes * 60 + seconds
    except (AttributeError, TypeError, ValueError):
        return 0.0


def _normalize_overlap_token(token: str) -> str:
    return re.sub(r"^\W+|\W+$", "", token, flags=re.UNICODE).casefold()


def _tokenize_with_spans(text: str) -> list[tuple[str, int, int]]:
    return [
        (_normalize_overlap_token(match.group(0)), match.start(), match.end())
        for match in WORD_RE.finditer(text)
    ]


def remove_leading_text_overlap(previous_text: str, current_text: str, min_overlap_tokens: int = 3) -> str:
    previous_tokens = [token for token, _, _ in _tokenize_with_spans(previous_text) if token]
    current_spans = [(token, start, end) for token, start, end in _tokenize_with_spans(current_text) if token]
    current_tokens = [token for token, _, _ in current_spans]

    max_overlap = min(len(previous_tokens), len(current_tokens))
    for overlap_size in range(max_overlap, min_overlap_tokens - 1, -1):
        if previous_tokens[-overlap_size:] == current_tokens[:overlap_size]:
            cut_at = current_spans[overlap_size - 1][2]
            return current_text[cut_at:].lstrip(" ,.;:!?-–—")

    return current_text


def _caption_entry_is_translated(entry: dict[str, Any]) -> bool:
    url = str(entry.get("url") or "")
    if not url:
        return False
    query = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
    return "tlang" in query


def select_subtitle_language(captions: dict[str, list[dict[str, Any]]], prefer_original: bool = False) -> str | None:
    languages = [lang for lang in captions if not lang.startswith("live_chat")]
    if not languages:
        return None

    if prefer_original:
        original_languages = [
            lang
            for lang in languages
            if any(not _caption_entry_is_translated(entry) for entry in captions.get(lang, []))
        ]
        if original_languages:
            return next(
                (lang for lang in SUBTITLE_LANGUAGE_PRIORITY if lang in original_languages),
                original_languages[0],
            )

    return next(
        (lang for lang in SUBTITLE_LANGUAGE_PRIORITY if lang in languages),
        languages[0],
    )


def _audio_format_score(fmt: dict[str, Any]) -> int:
    if not fmt.get("url"):
        return -1

    protocol = str(fmt.get("protocol") or "")
    if protocol and not protocol.startswith(("http", "https")):
        return -1

    score = 0
    if fmt.get("acodec") and fmt.get("acodec") != "none":
        score += 100
    if fmt.get("vcodec") == "none":
        score += 40

    ext = str(fmt.get("ext") or "").lower()
    if ext in {"m4a", "mp4"}:
        score += 30
    elif ext in {"webm", "mp3", "ogg", "opus"}:
        score += 15

    abr = fmt.get("abr") or fmt.get("tbr") or 0
    try:
        score += min(int(float(abr)), 320)
    except (TypeError, ValueError):
        pass

    return score


def select_audio_format(formats: list[dict[str, Any]]) -> dict[str, Any] | None:
    candidates = [(fmt, _audio_format_score(fmt)) for fmt in formats]
    candidates = [(fmt, score) for fmt, score in candidates if score >= 0]
    if not candidates:
        return None
    return max(candidates, key=lambda item: item[1])[0]


def _timecode_to_seconds(timecode: str) -> float:
    parts = str(timecode).split(":")
    if not parts:
        return 0
    try:
        values = [float(part) for part in parts]
    except ValueError:
        return 0
    if len(values) == 3:
        return values[0] * 3600 + values[1] * 60 + values[2]
    if len(values) == 2:
        return values[0] * 60 + values[1]
    return values[0]


def _normalize_chapters(chapters: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    normalized = []
    for chapter in chapters or []:
        title = str(chapter.get("title") or "").strip()
        if not title:
            continue
        try:
            start = float(chapter.get("start_time") or 0)
        except (TypeError, ValueError):
            start = 0
        normalized.append({"start_time": start, "title": title})
    return sorted(normalized, key=lambda item: item["start_time"])


def resolve_media_redirect_url(
    url: str,
    headers: dict[str, str] | None = None,
    timeout: int = 15,
    opener: Any = None,
) -> str:
    """
    Follow media redirects locally before giving the URL to Groq.

    Groq may reject YouTube/Googlevideo URLs that respond with a bare 302,
    while Python's opener follows that redirect and exposes the final URL.
    """
    opener = opener or urllib.request.build_opener()
    request_headers = dict(headers or {})
    if "User-Agent" not in request_headers:
        request_headers["User-Agent"] = "AI-Video-Transcriber/1.0"

    def open_url(method: str) -> str:
        extra_headers = dict(request_headers)
        if method == "GET":
            extra_headers.setdefault("Range", "bytes=0-0")
        request = urllib.request.Request(url, headers=extra_headers, method=method)
        with opener.open(request, timeout=timeout) as response:
            return response.geturl()

    try:
        return open_url("HEAD")
    except urllib.error.HTTPError as exc:
        if exc.code not in {403, 405, 501}:
            raise
        return open_url("GET")


class SubtitleAcquisitionError(RuntimeError):
    """The subtitle operation failed; caption availability is not established."""


def _ytdlp_base_opts(use_local_settings: bool) -> dict[str, Any]:
    opts: dict[str, Any] = {"quiet": True, "no_warnings": True, "noplaylist": True}
    if not use_local_settings:
        return opts
    settings = load_settings()
    browser = settings["ytdlp_cookies_from_browser"]
    cookie_file = settings["ytdlp_cookie_file"]
    if not isinstance(browser, str) or not isinstance(cookie_file, str):
        raise TypeError("yt-dlp cookie settings must be strings in settings.json.")
    if browser.strip() and cookie_file.strip():
        raise ValueError("Set only one yt-dlp cookie source in settings.json.")
    if browser.strip():
        opts["cookiesfrombrowser"] = (browser.strip().lower(),)
    if cookie_file.strip():
        opts["cookiefile"] = str(Path(cookie_file.strip()).expanduser())
    args = settings["ytdlp_extractor_args"]
    if isinstance(args, str):
        try:
            args = json.loads(args) if args.strip() else {}
        except json.JSONDecodeError:
            raise ValueError("ytdlp_extractor_args must be a valid JSON object.") from None
    if not isinstance(args, dict) or any(
        not isinstance(values, dict)
        or any(
            not isinstance(items, list) or not all(isinstance(item, str) for item in items)
            for items in values.values()
        )
        for values in args.values()
    ):
        raise ValueError("ytdlp_extractor_args must map extractors to options with lists of strings.")
    if args:
        opts["extractor_args"] = args
    return opts


def _subtitle_failure_detail(exc: Exception) -> str:
    # Do not expose signed URLs, extractor tokens, or browser profile paths in task errors.
    if isinstance(exc, ValueError) and str(exc).startswith(
        ("yt-dlp cookie settings", "Set only one yt-dlp", "ytdlp_extractor_args")
    ):
        return str(exc)
    if isinstance(exc, TypeError) and str(exc).startswith("yt-dlp cookie settings"):
        return str(exc)
    reason = str(exc).lower()
    if "sign in to confirm" in reason or "not a bot" in reason:
        return "The platform requires sign-in. Verify access or use a local audio file."
    status = re.search(r"\b(?:http error|status code:?)[ ]+(\d{3})\b", reason)
    if status:
        return f"The platform returned HTTP {status[1]}. Retry later or use a local audio file."
    return "Could not retrieve subtitles. Check platform access or use a local audio file."


class VideoProcessor:
    """Video processor, uses yt-dlp to get subtitles and direct audio URL."""

    # The unauthenticated web API must not inherit the operator's browser session.
    def __init__(self, *, use_local_ytdlp_settings: bool = False):
        self.use_local_ytdlp_settings = use_local_ytdlp_settings

    async def fetch_subtitles(self, url: str, output_dir: Path) -> tuple[str | None, str | None, str | None, str | None]:
        """
        Try to get subtitle text from the platform first, which is much faster than downloading audio.

        Returns:
            (subtitle_markdown, video_title, language_code, transcript_source).
            Missing markdown means the probe found no speech captions.
            A failed probe, download, or parse raises SubtitleAcquisitionError.
        """
        import asyncio

        output_dir.mkdir(exist_ok=True)
        unique_id = str(uuid.uuid4())[:8]
        sub_dir = output_dir / f"subs_{unique_id}"

        stage = "probe_failed"
        try:
            # 1. Fast probe: get video info and subtitle availability without downloading anything
            base_opts = _ytdlp_base_opts(self.use_local_ytdlp_settings)
            with yt_dlp.YoutubeDL(dict(base_opts)) as ydl:
                info = await asyncio.to_thread(ydl.extract_info, url, False)

            if not isinstance(info, dict):
                raise SubtitleAcquisitionError("probe_failed: The platform returned no video metadata.")
            video_title = info.get("title", "unknown")
            manual_subs: dict = info.get("subtitles") or {}
            auto_caps: dict = info.get("automatic_captions") or {}

            # Filter out non-speech tracks like live_chat
            manual_langs = [k for k in manual_subs if not k.startswith("live_chat")]
            auto_langs = [k for k in auto_caps if not k.startswith("live_chat")]

            if not manual_langs and not auto_langs:
                logger.info(f"Video has no available subtitles: {url}")
                return None, video_title, None, None

            # Prefer manual subtitles, then automatic subtitles
            prefer_manual = bool(manual_langs)
            candidate_langs = manual_langs if prefer_manual else auto_langs
            transcript_source = "youtube_manual_subtitles" if prefer_manual else "youtube_auto_subtitles"

            # Select language by priority: English > Simplified Chinese > Traditional Chinese > Others (take the first)
            prefer_lang = select_subtitle_language(
                manual_subs if prefer_manual else auto_caps,
                prefer_original=not prefer_manual,
            ) or candidate_langs[0]
            logger.info(
                f"Found {'manual' if prefer_manual else 'automatic'} subtitles, selected language: {prefer_lang}"
                f" ({len(candidate_langs)} candidates available)"
            )

            # 2. Download subtitles only, skip audio/video
            stage = "download_failed"
            sub_dir.mkdir(exist_ok=True)
            dl_opts = {
                **base_opts,
                "writesubtitles": prefer_manual,
                "writeautomaticsub": not prefer_manual,
                "subtitlesformat": "vtt/srt/best",
                "subtitleslangs": [prefer_lang],
                "skip_download": True,
                "outtmpl": str(sub_dir / "sub.%(ext)s"),
            }
            with yt_dlp.YoutubeDL(dl_opts) as ydl:
                await asyncio.to_thread(ydl.download, [url])

            # 3. Find downloaded subtitle files
            sub_files = list(sub_dir.glob("*.vtt")) + list(sub_dir.glob("*.srt"))
            if not sub_files:
                raise SubtitleAcquisitionError("download_failed: No subtitle file was downloaded.")

            sub_file = sub_files[0]

            # Extract language code from filename (e.g. sub.en.vtt → en)
            stem_parts = sub_file.stem.split(".")
            file_lang = stem_parts[-1] if len(stem_parts) > 1 else prefer_lang

            # 4. Parse subtitle file
            stage = "parse_failed"
            if sub_file.suffix == ".vtt":
                entries = self._parse_vtt(str(sub_file))
            else:
                entries = self._parse_srt(str(sub_file))

            if not entries:
                raise SubtitleAcquisitionError("parse_failed: The subtitle file has no readable cues.")

            # 5. Format to Markdown compatible with Whisper output
            formatted = self._format_subtitle_entries(entries, file_lang, chapters=info.get("chapters") or [])
            logger.info(f"Subtitle acquired successfully: lang={file_lang}, {len(entries)} entries")
            return formatted, video_title, file_lang, transcript_source

        except SubtitleAcquisitionError:
            raise
        except (yt_dlp.utils.YoutubeDLError, OSError, TypeError, ValueError) as exc:
            raise SubtitleAcquisitionError(f"{stage}: {_subtitle_failure_detail(exc)}") from None
        finally:
            if sub_dir.exists():
                shutil.rmtree(sub_dir, ignore_errors=True)

    # ------------------------------------------------------------------
    # Subtitle parsing helper methods
    # ------------------------------------------------------------------

    def _parse_vtt(self, filepath: str) -> list:
        """Parse WebVTT subtitle file, return deduplicated entry list.

        Special handling for YouTube automatic subtitles' 'rolling append' format:
        The same sentence is split into multiple cues appended word by word, keep only the 'final version' of each group.
        """
        raw_entries = []
        seen_texts: set = set()

        try:
            with open(filepath, "r", encoding="utf-8") as f:
                content = f.read()
        except (OSError, UnicodeDecodeError) as e:
            logger.error(f"Failed to read VTT file: {e}")
            return []

        # Remove WEBVTT file header, split cue blocks by blank lines
        content = re.sub(r"^WEBVTT[^\n]*\n", "", content)
        blocks = re.split(r"\n{2,}", content.strip())

        for block in blocks:
            block = block.strip()
            if not block:
                continue

            lines = block.split("\n")
            timing_idx = next((i for i, line in enumerate(lines) if "-->" in line), -1)
            if timing_idx < 0:
                continue

            timing_line = lines[timing_idx]
            text_lines = lines[timing_idx + 1:]

            match = re.match(
                r"(\d{1,2}:\d{2}(?::\d{2})?(?:[.,]\d+)?)\s*-->\s*"
                r"(\d{1,2}:\d{2}(?::\d{2})?(?:[.,]\d+)?)",
                timing_line,
            )
            if not match:
                continue

            start_str = self._normalize_time(match.group(1))
            end_str = self._normalize_time(match.group(2))

            raw_text = " ".join(text_lines)
            # Remove HTML / VTT inline tags (including YouTube word-by-word timecode tags)
            text = re.sub(r"<[^>]+>", "", raw_text)
            text = (
                text.replace("&amp;", "&")
                    .replace("&lt;", "<")
                    .replace("&gt;", ">")
                    .replace("&nbsp;", " ")
                    .replace("&#39;", "'")
                    .replace("&quot;", '"')
                    .strip()
            )
            # Merge inline extra whitespace
            text = re.sub(r"\s+", " ", text).strip()

            if not text or text in seen_texts:
                continue

            seen_texts.add(text)
            raw_entries.append({"start": start_str, "end": end_str, "text": text})

        # -- Secondary deduplication: filter intermediate states of YouTube rolling append ----------
        # If the text of entry i is a starting substring of entry i+1, entry i is an intermediate state, discard it.
        # Also discard purely blank/single-character noise entries.
        if not raw_entries:
            return []

        entries = []
        for i, entry in enumerate(raw_entries):
            text = entry["text"]
            if len(text) < 2:
                continue
            # Check if subsequent entries start with the current text (feature of rolling append)
            is_intermediate = False
            for j in range(i + 1, min(i + 4, len(raw_entries))):
                next_text = raw_entries[j]["text"]
                if next_text.startswith(text) and len(next_text) > len(text):
                    is_intermediate = True
                    break
            if not is_intermediate:
                entries.append(entry)

        return entries

    def _parse_srt(self, filepath: str) -> list:
        """Parse SRT subtitle file, return deduplicated entry list."""
        entries = []
        seen_texts: set = set()

        try:
            with open(filepath, "r", encoding="utf-8") as f:
                content = f.read()
        except (OSError, UnicodeDecodeError) as e:
            logger.error(f"Failed to read SRT file: {e}")
            return []

        blocks = re.split(r"\n{2,}", content.strip())

        for block in blocks:
            lines = block.strip().split("\n")
            timing_idx = next((i for i, line in enumerate(lines) if "-->" in line), -1)
            if timing_idx < 0:
                continue

            timing_line = lines[timing_idx]
            text_lines = lines[timing_idx + 1:]

            match = re.match(
                r"(\d{1,2}:\d{2}:\d{2}[.,]\d+)\s*-->\s*(\d{1,2}:\d{2}:\d{2}[.,]\d+)",
                timing_line,
            )
            if not match:
                continue

            start_str = self._normalize_time(match.group(1))
            end_str = self._normalize_time(match.group(2))

            text = " ".join(text_lines)
            text = re.sub(r"<[^>]+>", "", text).strip()

            if not text or text in seen_texts:
                continue

            seen_texts.add(text)
            entries.append({"start": start_str, "end": end_str, "text": text})

        return entries

    def _normalize_time(self, time_str: str) -> str:
        """Uniformly convert HH:MM:SS.mmm or MM:SS.mmm to MM:SS format."""
        time_str = re.sub(r"[.,]\d+$", "", time_str)
        parts = time_str.split(":")
        if len(parts) == 3:
            h, m, s = int(parts[0]), int(parts[1]), int(parts[2])
            return f"{h * 60 + m:02d}:{s:02d}"
        elif len(parts) == 2:
            m, s = int(parts[0]), int(parts[1])
            return f"{m:02d}:{s:02d}"
        return time_str

    def _format_subtitle_entries(self, entries: list, language: str, chapters: list[dict[str, Any]] | None = None) -> str:
        """Format subtitle entries into Markdown compatible with Whisper output for direct use by downstream pipelines."""
        lines = [
            "# Video Transcription",
            "",
            f"**Detected Language:** {language}",
            "**Language Probability:** 1.00",
            "",
            "## Transcription Content",
            "",
        ]
        previous_text = ""
        normalized_chapters = _normalize_chapters(chapters)
        chapter_index = 0
        for entry in entries:
            entry_start = _timecode_to_seconds(entry.get("start", "0"))
            while chapter_index < len(normalized_chapters) and normalized_chapters[chapter_index]["start_time"] <= entry_start:
                lines.append(f"## {normalized_chapters[chapter_index]['title']}")
                lines.append("")
                chapter_index += 1

            entry_text = remove_leading_text_overlap(previous_text, entry["text"])
            if not entry_text:
                previous_text = entry["text"]
                continue
            lines.append(f"**[{entry['start']} - {entry['end']}]**")
            lines.append("")
            lines.append(entry_text)
            lines.append("")
            previous_text = entry["text"]
        return "\n".join(lines)

    async def extract_audio_url(self, url: str) -> dict[str, Any]:
        """
        Resolve a direct audio URL with yt-dlp without downloading media.
        """
        import asyncio

        ydl_opts = {
            **_ytdlp_base_opts(self.use_local_ytdlp_settings),
            "format": "bestaudio[ext=m4a]/bestaudio/best",
            "skip_download": True,
        }

        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = await asyncio.to_thread(ydl.extract_info, url, False)
        except Exception as e:
            logger.error(f"Failed to get audio URL: {e}")
            raise TranscriptionError(f"Cannot resolve video audio URL: {e}") from e

        selected = None
        if info.get("url") and _audio_format_score(info) >= 0:
            selected = info
        else:
            selected = select_audio_format(info.get("formats") or [])

        audio_url = ""
        http_headers = {}
        if selected and selected.get("url"):
            audio_url = selected["url"]
            http_headers = selected.get("http_headers") or info.get("http_headers") or {}
            try:
                resolved_audio_url = await asyncio.to_thread(
                    resolve_media_redirect_url,
                    audio_url,
                    http_headers,
                )
                if resolved_audio_url != audio_url:
                    logger.info("Resolved audio URL redirect: %s -> %s", audio_url[:80], resolved_audio_url[:80])
                audio_url = resolved_audio_url
            except (OSError, ValueError, urllib.error.URLError) as e:
                logger.warning("Audio URL redirect resolution failed; using original yt-dlp URL: %s", e)

        if not selected or not selected.get("url"):
            raise TranscriptionError("No direct audio URL readable by Groq was found")

        logger.info(
            "Resolved direct audio URL: title=%s format=%s ext=%s",
            info.get("title", "unknown"),
            selected.get("format_id", "unknown"),
            selected.get("ext", "unknown"),
        )

        return {
            "title": info.get("title", "unknown"),
            "duration": info.get("duration"),
            "audio_url": audio_url,
            "format_id": selected.get("format_id"),
            "format_note": selected.get("format_note"),
            "ext": selected.get("ext"),
            "protocol": selected.get("protocol"),
            "http_headers": http_headers,
        }

    async def download_and_convert(self, url: str, output_dir: Path) -> tuple[str, str]:
        """
        Download the best available audio track and normalize it to mono 16 kHz M4A.
        """
        try:
            output_dir.mkdir(exist_ok=True)

            unique_id = str(uuid.uuid4())[:8]
            output_template = str(output_dir / f"audio_{unique_id}.%(ext)s")

            ydl_opts = {
                **_ytdlp_base_opts(self.use_local_ytdlp_settings),
                "format": "bestaudio/best",
                "outtmpl": output_template,
            }

            logger.info("Downloading audio for local transcription: %s", url)

            import asyncio
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = await asyncio.to_thread(ydl.extract_info, url, False)
                video_title = info.get('title', 'unknown')
                expected_duration = info.get('duration') or 0
                logger.info("Downloaded video info: %s", video_title)
                await asyncio.to_thread(ydl.download, [url])

            source_audio_file = ''
            for ext in ['m4a', 'webm', 'mp4', 'mp3', 'wav', 'opus', 'ogg']:
                potential_file = str(output_dir / f"audio_{unique_id}.{ext}")
                if os.path.exists(potential_file):
                    source_audio_file = potential_file
                    break
            if not source_audio_file:
                raise TranscriptionError('Audio file was not downloaded')

            ffmpeg_path = ensure_ffmpeg_binary()
            audio_file = str(output_dir / f"audio_{unique_id}_normalized.m4a")
            convert_cmd = [
                ffmpeg_path,
                '-y',
                '-i', source_audio_file,
                '-vn',
                '-ac', '1',
                '-ar', '16000',
                '-c:a', 'aac',
                '-b:a', '192k',
                '-movflags', '+faststart',
                audio_file,
            ]
            await asyncio.to_thread(
                subprocess.run, convert_cmd, check=True, capture_output=True, text=True
            )

            actual_duration = probe_duration_with_ffmpeg(audio_file, ffmpeg_path)
            if expected_duration and actual_duration and abs(actual_duration - expected_duration) / expected_duration > 0.1:
                logger.warning(
                    "Audio duration mismatch detected (expected %.2fs, actual %.2fs), repackaging output",
                    expected_duration,
                    actual_duration,
                )
                fixed_path = str(output_dir / f"audio_{unique_id}_fixed.m4a")
                fix_cmd = [
                    ffmpeg_path,
                    '-y',
                    '-i', audio_file,
                    '-vn',
                    '-c:a', 'aac',
                    '-b:a', '160k',
                    '-movflags', '+faststart',
                    fixed_path,
                ]
                await asyncio.to_thread(
                    subprocess.run, fix_cmd, check=True, capture_output=True, text=True
                )
                Path(audio_file).unlink(missing_ok=True)
                audio_file = fixed_path

            if source_audio_file != audio_file and os.path.exists(source_audio_file):
                try:
                    os.remove(source_audio_file)
                except OSError:
                    logger.debug('Could not remove source audio file: %s', source_audio_file)

            logger.info("Normalized local transcription audio saved: %s", audio_file)
            return audio_file, video_title

        except Exception as e:
            logger.error("Audio download/conversion failed: %s", e)
            raise TranscriptionError(f"Audio download/conversion failed: {e}") from e

    async def download_audio_for_upload(self, url: str, output_dir: Path) -> tuple[str, str]:
        """
        Download the original audio container for Groq file upload.

        This path intentionally avoids ffmpeg postprocessing. It is used only
        when Groq cannot fetch a temporary remote media URL itself.
        """
        import asyncio

        output_dir.mkdir(exist_ok=True)
        unique_id = str(uuid.uuid4())[:8]
        output_template = str(output_dir / f"upload_audio_{unique_id}.%(ext)s")
        ydl_opts = {
            **_ytdlp_base_opts(self.use_local_ytdlp_settings),
            "format": "bestaudio[ext=m4a]/bestaudio[ext=mp3]/bestaudio[ext=webm]/bestaudio/best",
            "outtmpl": output_template,
        }

        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = await asyncio.to_thread(ydl.extract_info, url, False)
                video_title = info.get("title", "unknown")
                await asyncio.to_thread(ydl.download, [url])

            candidates = list(output_dir.glob(f"upload_audio_{unique_id}.*"))
            if not candidates:
                raise TranscriptionError("Downloaded audio file not found")

            audio_file = str(candidates[0])
            logger.info("Audio file downloaded for Groq upload: %s", audio_file)
            return audio_file, video_title
        except Exception as e:
            logger.error("Failed to download audio file: %s", e)
            raise TranscriptionError(f"Failed to download audio file: {e}") from e
    
    def get_video_info(self, url: str) -> dict:
        """
        Get video information
        
        Args:
            url: Video link
            
        Returns:
            Video information dictionary
        """
        try:
            with yt_dlp.YoutubeDL(_ytdlp_base_opts(self.use_local_ytdlp_settings)) as ydl:
                info = ydl.extract_info(url, download=False)
                return {
                    'title': info.get('title', ''),
                    'duration': info.get('duration', 0),
                    'uploader': info.get('uploader', ''),
                    'upload_date': info.get('upload_date', ''),
                    'description': info.get('description', ''),
                    'view_count': info.get('view_count', 0),
                }
        except (yt_dlp.utils.YoutubeDLError, OSError, TypeError) as e:
            logger.error(f"Failed to get video info: {e!s}")
            raise TranscriptionError(f"Failed to get video info: {e!s}") from e
