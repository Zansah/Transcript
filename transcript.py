#!/usr/bin/env python3
"""
Universal Transcriber — YouTube videos AND local video/audio files.

Automatically detects whether your input is a YouTube URL/ID or a local
file path, and uses the right method:
  - YouTube  -> pulls existing captions via youtube-transcript-api (fast, free)
  - Local file -> transcribes audio with Whisper (works offline)

Setup:
    python3 -m pip install youtube-transcript-api openai-whisper
    brew install ffmpeg        # needed for local files (Whisper uses it)

Usage:
    python3 transcribe.py                                # interactive prompt
    python3 transcribe.py "https://youtube.com/watch?v=..."
    python3 transcribe.py "/path/to/video.mp4"
    python3 transcribe.py "/path/to/video.mp4" --model small --srt
    python3 transcribe.py "<youtube_url>" --lang es en
"""

import argparse
import re
import sys
from pathlib import Path
from typing import Optional

OUTPUT_DIR = Path(__file__).resolve().parent / "transcripts"
VALID_MODELS = ["tiny", "base", "small", "medium", "large"]


# ---------- Shared helpers ----------

def save_transcript(name: str, text: str) -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / f"{name}_transcript.txt"
    out_path.write_text(text, encoding="utf-8")
    return out_path


def preview(text: str):
    print("\n--- Preview (first 500 characters) ---")
    print(text[:500] + ("..." if len(text) > 500 else ""))


# ---------- YouTube path ----------

def extract_video_id(url: str) -> Optional[str]:
    url = url.strip()
    if re.fullmatch(r"[0-9A-Za-z_-]{11}", url):
        return url
    patterns = [
        r"(?:v=|\/)([0-9A-Za-z_-]{11})(?:[?&]|$)",
        r"youtu\.be\/([0-9A-Za-z_-]{11})",
        r"embed\/([0-9A-Za-z_-]{11})",
        r"shorts\/([0-9A-Za-z_-]{11})",
    ]
    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            return match.group(1)
    return None


def is_youtube_input(text: str) -> bool:
    text = text.strip()
    if "youtube.com" in text or "youtu.be" in text:
        return True
    # bare 11-character video ID (and not an existing local path)
    if re.fullmatch(r"[0-9A-Za-z_-]{11}", text) and not Path(text).exists():
        return True
    return False


def handle_youtube(video_input: str, languages: list[str]):
    from youtube_transcript_api import YouTubeTranscriptApi
    from youtube_transcript_api._errors import (
        TranscriptsDisabled,
        NoTranscriptFound,
        VideoUnavailable,
    )

    video_id = extract_video_id(video_input)
    if not video_id:
        print("Could not extract a valid video ID from that input.")
        sys.exit(1)

    print(f"\nVideo ID: {video_id}")
    print(f"Fetching YouTube transcript (preferred languages: {languages})...")

    ytt_api = YouTubeTranscriptApi()
    try:
        fetched = ytt_api.fetch(video_id, languages=languages)
        text = "\n".join(s.text for s in fetched)
    except NoTranscriptFound:
        try:
            transcript_list = ytt_api.list(video_id)
            available = next(iter(transcript_list))
            fetched = available.fetch()
            text = "\n".join(s.text for s in fetched)
            print(f"  (Note: requested language not available — using '{available.language}')")
        except Exception as e:
            print(f"✗ No transcript available in any language: {e}")
            sys.exit(1)
    except TranscriptsDisabled:
        print("✗ Transcripts are disabled for this video.")
        sys.exit(1)
    except VideoUnavailable:
        print("✗ Video is unavailable (private, deleted, or invalid ID).")
        sys.exit(1)
    except Exception as e:
        print(f"✗ Unexpected error: {e}")
        sys.exit(1)

    out_path = save_transcript(video_id, text)
    print(f"\n✓ Transcript saved to {out_path}")
    preview(text)


# ---------- Local file path ----------

def fmt_srt_time(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds - int(seconds)) * 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"


def save_srt(name: str, segments: list) -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / f"{name}.srt"
    lines = []
    for i, seg in enumerate(segments, start=1):
        lines.append(str(i))
        lines.append(f"{fmt_srt_time(seg['start'])} --> {fmt_srt_time(seg['end'])}")
        lines.append(seg["text"].strip())
        lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def handle_local(file_input: str, model_size: str, language: Optional[str], want_srt: bool):
    try:
        import whisper
    except ImportError:
        print("Whisper is not installed. Run:\n  python3 -m pip install openai-whisper")
        sys.exit(1)

    filepath = Path(file_input).expanduser().strip('"') if isinstance(file_input, str) else file_input
    filepath = Path(str(file_input).strip().strip('"')).expanduser()

    if not filepath.exists():
        print(f"File not found: {filepath}")
        sys.exit(1)

    print(f"Loading Whisper model '{model_size}' (first run downloads it)...")
    model = whisper.load_model(model_size)

    print(f"Transcribing '{filepath.name}'... (can take a while for long files)")
    result = model.transcribe(str(filepath), language=language, verbose=False)
    text = result["text"].strip()

    out_path = save_transcript(filepath.stem, text)
    print(f"\n✓ Transcript saved to {out_path}")

    if want_srt:
        srt_path = save_srt(filepath.stem, result.get("segments", []))
        print(f"✓ Subtitles saved to {srt_path}")

    preview(text)


# ---------- Entry point ----------

def main():
    parser = argparse.ArgumentParser(
        description="Transcribe a YouTube video (by URL/ID) or a local video/audio file."
    )
    parser.add_argument("input", nargs="?", help="YouTube URL/ID, or path to a local file")
    parser.add_argument(
        "--lang", nargs="+", default=["en"],
        help="[YouTube] Preferred language codes in priority order (default: en)",
    )
    parser.add_argument(
        "--model", choices=VALID_MODELS, default="base",
        help="[Local file] Whisper model size (default: base)",
    )
    parser.add_argument(
        "--language", default=None,
        help="[Local file] Force a language code (default: auto-detect)",
    )
    parser.add_argument(
        "--srt", action="store_true",
        help="[Local file] Also save a timestamped .srt subtitle file",
    )
    args = parser.parse_args()

    user_input = args.input or input("Enter a YouTube URL/ID or a local file path: ").strip()
    if not user_input:
        print("No input provided.")
        sys.exit(1)

    if is_youtube_input(user_input):
        handle_youtube(user_input, args.lang)
    else:
        handle_local(user_input, args.model, args.language, args.srt)


if __name__ == "__main__":
    main()