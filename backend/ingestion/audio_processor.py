"""Transcribe audio and group its timestamped segments into fixed-length windows."""

from __future__ import annotations

import logging
import math
import tempfile
from pathlib import Path

from backend.ingestion.media_limits import decode_audio as _to_wav, transcribe_bounded as _transcribe
from backend.schemas import Chunk

logger = logging.getLogger(__name__)

_SUPPORTED_EXTENSIONS = {".mp3", ".wav", ".m4a", ".ogg", ".flac", ".aac", ".wma"}


def _build_chunks(
    source_id: str,
    segments: list[dict],
    window_sec: float,
) -> list[Chunk]:
    """Assign each segment to the window containing its start time."""
    if not math.isfinite(window_sec) or window_sec < 1:
        raise ValueError("Audio chunk window must be at least one second.")

    chunks: list[Chunk] = []
    window_start = 0.0
    window_end = window_sec
    buffer: list[dict] = []

    def append_chunk() -> None:
        text = " ".join(segment["text"] for segment in buffer)
        chunks.append(
            Chunk(
                id=f"{source_id}_chunk_{len(chunks)}",
                text=text.strip(),
                source_id=source_id,
                modality="audio",
                metadata={
                    "start_time": window_start,
                    "end_time": buffer[-1]["end"],
                },
            )
        )

    for segment in segments:
        while segment["start"] >= window_end:
            if buffer:
                append_chunk()
                buffer.clear()
            window_start = window_end
            window_end += window_sec
        buffer.append(segment)

    if buffer:
        append_chunk()
    return chunks


def process_audio(audio_path: str | Path, config: dict) -> list[Chunk]:
    audio_path = Path(audio_path)

    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    if audio_path.suffix.lower() not in _SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{audio_path.suffix}'. "
            f"audio_processor handles: {', '.join(sorted(_SUPPORTED_EXTENSIONS))}"
        )

    source_id = audio_path.stem
    window_sec = float(config.get("audio_processor", {}).get("chunk_window_sec", 60.0))
    if not math.isfinite(window_sec) or window_sec < 1:
        raise ValueError("Audio chunk window must be at least one second.")

    with tempfile.TemporaryDirectory() as tmp_dir:
        logger.info(f"[{source_id}] Converting to WAV…")
        wav_path = _to_wav(audio_path, tmp_dir)

        logger.info(f"[{source_id}] Transcribing with Whisper ({config['whisper']['model_size']})…")
        segments = _transcribe(wav_path, config)
        logger.info(f"[{source_id}] {len(segments)} transcript segments")

        logger.info(f"[{source_id}] Building chunks (window={window_sec}s)…")
        chunks = _build_chunks(source_id, segments, window_sec)

    logger.info(f"[{source_id}] Done — {len(chunks)} chunks produced")
    return chunks
