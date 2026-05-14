"""
Task 3: Multimodal ingestion pipeline for campaign videos.

Pipeline:
  1. Extract audio from video (moviepy)
  2. Transcribe audio with Whisper → timestamped segments
  3. Sample video frames at 1 fps (opencv)
  4. Describe each frame with LLaVA (via Ollama)
  5. Embed all text chunks (transcript + descriptions) into FAISS

Requires:
  - Ollama running: ollama serve
  - llava model pulled: ollama pull llava

Usage:
    python ingest_multimodal.py --videos data/videos/
    python ingest_multimodal.py --videos data/videos/ --whisper-model small --fps 0.5
    python ingest_multimodal.py --videos data/videos/ --force-rebuild
"""

import argparse
import os
import tempfile
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

from ingest import build_embedder
from llava_vqa import ask_image, check_ollama

load_dotenv()

FAISS_INDEX_V2_PATH = os.getenv("FAISS_INDEX_V2_PATH", "./faiss_index_v2")
FRAMES_DIR = "./data/frames"


def extract_audio(video_path: str) -> str:
    """Extract audio track from video and save as a temporary WAV file."""
    from moviepy import VideoFileClip

    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp.close()
    clip = VideoFileClip(video_path)
    clip.audio.write_audiofile(tmp.name, verbose=False, logger=None)
    clip.close()
    return tmp.name


def transcribe(wav_path: str, model_size: str = "base") -> list[dict]:
    """Transcribe audio with Whisper. Returns list of timestamped segments.

    Each segment: {"text": str, "start": float, "end": float}
    """
    import whisper

    print(f"    Loading Whisper ({model_size})...")
    model = whisper.load_model(model_size)
    result = model.transcribe(wav_path, language="ru", verbose=False)
    segments = [
        {"text": seg["text"].strip(), "start": seg["start"], "end": seg["end"]}
        for seg in result.get("segments", [])
        if seg["text"].strip()
    ]
    return segments


def sample_frames(video_path: str, fps: float = 1.0, out_dir: str = FRAMES_DIR) -> list[dict]:
    """Extract frames from video at the given rate.

    Returns list of {"path": str, "timestamp": float}.
    """
    import cv2

    video_name = Path(video_path).stem
    frame_dir = Path(out_dir) / video_name
    frame_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    frame_interval = int(video_fps / fps) if fps < video_fps else 1

    frames = []
    frame_idx = 0
    saved_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % frame_interval == 0:
            timestamp = frame_idx / video_fps
            frame_path = str(frame_dir / f"frame_{saved_idx:05d}_{timestamp:.1f}s.jpg")
            cv2.imwrite(frame_path, frame)
            frames.append({"path": frame_path, "timestamp": timestamp})
            saved_idx += 1
        frame_idx += 1
    cap.release()
    return frames


def describe_frame(image_path: str) -> str:
    """Generate a text description of a video frame using LLaVA."""
    question = (
        "Describe this video frame briefly in 1-2 sentences. "
        "Focus on: who is visible, what they are doing, and any text or symbols present."
    )
    return ask_image(image_path, question)


def _format_timestamp(seconds: float) -> str:
    m = int(seconds // 60)
    s = int(seconds % 60)
    return f"{m:02d}:{s:02d}"


def build_chunks(
    video_path: str,
    whisper_model: str = "base",
    fps: float = 1.0,
    describe_frames: bool = True,
) -> list[Document]:
    """Build Document chunks from a single video file.

    Chunks come from:
    - Transcript segments (type="transcript")
    - Frame descriptions (type="frame"), sampled at `fps` rate
    """
    video_name = Path(video_path).stem
    print(f"  [{video_name}] Extracting audio...")
    wav_path = extract_audio(video_path)

    print(f"  [{video_name}] Transcribing with Whisper ({whisper_model})...")
    segments = transcribe(wav_path, whisper_model)
    Path(wav_path).unlink(missing_ok=True)

    chunks = []

    # Transcript chunks
    for seg in segments:
        ts = _format_timestamp(seg["start"])
        content = f"[{ts}] {seg['text']}"
        chunks.append(
            Document(
                page_content=content,
                metadata={
                    "source": Path(video_path).name,
                    "video_name": video_name,
                    "timestamp": seg["start"],
                    "timestamp_str": ts,
                    "type": "transcript",
                    "frame_path": None,
                },
            )
        )

    # Frame description chunks
    if describe_frames:
        print(f"  [{video_name}] Sampling frames at {fps} fps...")
        frames = sample_frames(video_path, fps)
        print(f"  [{video_name}] Describing {len(frames)} frames with LLaVA...")
        for i, frame in enumerate(frames):
            description = describe_frame(frame["path"])
            ts = _format_timestamp(frame["timestamp"])
            content = f"[{ts}] Frame: {description}"
            chunks.append(
                Document(
                    page_content=content,
                    metadata={
                        "source": Path(video_path).name,
                        "video_name": video_name,
                        "timestamp": frame["timestamp"],
                        "timestamp_str": ts,
                        "type": "frame",
                        "frame_path": frame["path"],
                    },
                )
            )
            if (i + 1) % 10 == 0:
                print(f"    ... {i + 1}/{len(frames)} frames described")

    print(f"  [{video_name}] Built {len(chunks)} chunks ({len(segments)} transcript, {len(frames) if describe_frames else 0} frames)")
    return chunks


def ingest_videos(
    video_dir: str,
    index_path: str = FAISS_INDEX_V2_PATH,
    whisper_model: str = "base",
    fps: float = 1.0,
    describe_frames: bool = True,
    embedder: HuggingFaceEmbeddings | None = None,
) -> None:
    """Process all videos in a directory and build a FAISS index."""
    video_dir = Path(video_dir)
    video_paths = sorted(
        p for p in video_dir.iterdir()
        if p.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv", ".webm"}
    )
    if not video_paths:
        print(f"No video files found in {video_dir}")
        return

    print(f"Found {len(video_paths)} video(s)")
    if embedder is None:
        embedder = build_embedder()

    all_chunks: list[Document] = []
    for vp in video_paths:
        print(f"\nProcessing: {vp.name}")
        chunks = build_chunks(str(vp), whisper_model, fps, describe_frames)
        all_chunks.extend(chunks)

    if not all_chunks:
        print("No chunks created — nothing to index.")
        return

    print(f"\nIndexing {len(all_chunks)} chunks into FAISS...")
    vectorstore = FAISS.from_documents(all_chunks, embedder)
    vectorstore.save_local(index_path)
    print(f"Multimodal index saved to {index_path}/")

    # Print summary
    transcript_count = sum(1 for c in all_chunks if c.metadata["type"] == "transcript")
    frame_count = sum(1 for c in all_chunks if c.metadata["type"] == "frame")
    print(f"  Transcript chunks: {transcript_count}")
    print(f"  Frame description chunks: {frame_count}")


def main():
    parser = argparse.ArgumentParser(description="Multimodal video ingestion pipeline")
    parser.add_argument("--videos", required=True, help="Directory containing video files")
    parser.add_argument(
        "--index-path", default=FAISS_INDEX_V2_PATH, help="Output FAISS index path"
    )
    parser.add_argument(
        "--whisper-model",
        default="base",
        choices=["tiny", "base", "small", "medium"],
        help="Whisper model size (default: base, ~150MB)",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=1.0,
        help="Frames per second to sample (default: 1.0)",
    )
    parser.add_argument(
        "--no-frames",
        action="store_true",
        help="Skip frame description step (transcripts only)",
    )
    parser.add_argument(
        "--force-rebuild",
        action="store_true",
        help="Rebuild index even if it already exists",
    )
    args = parser.parse_args()

    if Path(args.index_path).exists() and not args.force_rebuild:
        print(f"Index already exists: {args.index_path}/")
        print("Use --force-rebuild to rebuild.")
        return

    describe_frames = not args.no_frames
    if describe_frames and not check_ollama():
        print(
            "WARNING: Ollama not running or llava not found.\n"
            "Frame descriptions will be skipped. Use --no-frames to suppress this warning.\n"
            "To enable: ollama serve && ollama pull llava"
        )
        describe_frames = False

    ingest_videos(
        args.videos,
        args.index_path,
        args.whisper_model,
        args.fps,
        describe_frames,
    )

    print("\nDone. Start the v2 app:")
    print("  streamlit run political_assistant_v2.py")


if __name__ == "__main__":
    main()
