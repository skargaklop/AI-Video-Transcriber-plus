import asyncio
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
import yt_dlp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from settings import DEFAULT_SETTINGS  # noqa: E402
from video_processor import SubtitleAcquisitionError, VideoProcessor  # noqa: E402


def test_failed_probe_is_not_missing_captions(tmp_path):
    with patch("video_processor.yt_dlp.YoutubeDL") as constructor:
        extract = constructor.return_value.__enter__.return_value.extract_info
        extract.side_effect = yt_dlp.utils.DownloadError("HTTP Error 429: secret-query")
        with pytest.raises(SubtitleAcquisitionError, match=r"^probe_failed: .*HTTP 429") as error:
            asyncio.run(VideoProcessor().fetch_subtitles("https://example.test", tmp_path))
        assert "secret-query" not in str(error.value)
        extract.side_effect = None
        extract.return_value = {"title": "No captions"}
        assert asyncio.run(VideoProcessor().fetch_subtitles("https://example.test", tmp_path)) == (
            None, "No captions", None, None,
        )


def test_cookie_configuration_is_local_and_reaches_both_subtitle_requests(tmp_path):
    options = {**DEFAULT_SETTINGS, "ytdlp_cookies_from_browser": "chrome",
               "ytdlp_extractor_args": '{"youtube":{"lang":["uk"]}}'}
    with (
        patch("video_processor.load_settings", return_value=options),
        patch("video_processor.yt_dlp.YoutubeDL") as constructor,
    ):
        downloader = constructor.return_value.__enter__.return_value
        downloader.extract_info.return_value = {"subtitles": {"en": [{"ext": "vtt"}]}}
        for processor in (VideoProcessor(), VideoProcessor(use_local_ytdlp_settings=True)):
            with pytest.raises(SubtitleAcquisitionError, match="^download_failed:"):
                asyncio.run(processor.fetch_subtitles("https://example.test", tmp_path))

    anonymous_probe, anonymous_download, local_probe, local_download = (
        call.args[0] for call in constructor.call_args_list
    )
    for opts in (anonymous_probe, anonymous_download):
        assert "cookiesfrombrowser" not in opts
        assert "extractor_args" not in opts
    for opts in (local_probe, local_download):
        assert opts["cookiesfrombrowser"] == ("chrome",)
        assert opts["extractor_args"] == {"youtube": {"lang": ["uk"]}}
    assert not list(tmp_path.iterdir())


def test_platform_task_exposes_failed_probe_in_source_status(tmp_path):
    import main

    task_id = "subtitle-probe-failed"
    tasks = {task_id: {"status": "processing"}}
    with (
        patch.object(main, "tasks", tasks),
        patch.object(main, "TEMP_DIR", tmp_path),
        patch.object(main, "save_tasks"),
        patch("video_processor.yt_dlp.YoutubeDL") as constructor,
    ):
        extract = constructor.return_value.__enter__.return_value.extract_info
        extract.side_effect = yt_dlp.utils.DownloadError("Sign in to confirm you're not a bot")
        asyncio.run(main.process_video_task(
            task_id, "https://youtu.be/example", transcription_sources_raw="platform",
        ))

    assert tasks[task_id]["status"] == "error"
    assert tasks[task_id]["error"].startswith("probe_failed:")
    assert tasks[task_id]["source_statuses"][0]["detail"] == tasks[task_id]["error"]
