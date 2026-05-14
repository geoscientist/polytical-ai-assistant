"""
Extended RAG pipeline with multimodal video search (v2).

Extends PoliticalRAGPipeline with:
- Video content search via faiss_index_v2
- Results include timestamps and frame thumbnails
- Gracefully falls back to text-only if multimodal index not found
"""

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_core.messages import HumanMessage, SystemMessage

from rag_pipeline import PoliticalRAGPipeline, format_context

load_dotenv()

FAISS_INDEX_V2_PATH = os.getenv("FAISS_INDEX_V2_PATH", "./faiss_index_v2")

VIDEO_SYSTEM_PROMPT = """You are a political media analyst. Answer the user's question based on
transcripts and visual descriptions from political campaign videos.

Each excerpt is timestamped. When referencing information, mention the timestamp and video name.
If the answer is not found in the provided excerpts, say so clearly.

Video content excerpts:
{context}"""


def _format_video_context(docs: list) -> str:
    parts = []
    for doc in docs:
        meta = doc.metadata
        video = meta.get("video_name", meta.get("source", "unknown"))
        ts = meta.get("timestamp_str", "??:??")
        chunk_type = meta.get("type", "transcript")
        header = f"[{video} | {ts} | {chunk_type}]"
        parts.append(f"{header}\n{doc.page_content}")
    return "\n\n---\n\n".join(parts)


class MultimodalRAGPipeline(PoliticalRAGPipeline):
    """Text RAG + multimodal video search."""

    def __init__(
        self,
        index_path: str | None = None,
        v2_index_path: str = FAISS_INDEX_V2_PATH,
    ):
        super().__init__(index_path or os.getenv("FAISS_INDEX_PATH", "./faiss_index"))
        self._v2_vectorstore: FAISS | None = None
        self._v2_index_path = v2_index_path
        self._load_v2_index()

    def _load_v2_index(self) -> None:
        if not Path(self._v2_index_path).exists():
            return
        try:
            self._v2_vectorstore = FAISS.load_local(
                self._v2_index_path,
                self._embedder,
                allow_dangerous_deserialization=True,
            )
            print(f"Multimodal index loaded: {self._v2_index_path}")
        except Exception as e:
            print(f"Warning: could not load multimodal index: {e}")

    @property
    def has_video_index(self) -> bool:
        return self._v2_vectorstore is not None

    def search_video(self, query: str, top_k: int = 5) -> list:
        """Search video content (transcripts + frame descriptions) by semantic query."""
        if not self._v2_vectorstore:
            return []
        return self._v2_vectorstore.similarity_search(query, k=top_k)

    def ask_with_media(self, query: str, top_k: int = 5) -> dict:
        """Answer a question using video content.

        Returns:
            {
                "answer": str,
                "sources": [{"timestamp": float, "timestamp_str": str,
                             "frame_path": str|None, "video_name": str,
                             "excerpt": str, "type": str}]
            }
        """
        docs = self.search_video(query, top_k)
        if not docs:
            return {
                "answer": "No video content indexed. Run: python ingest_multimodal.py --videos data/videos/",
                "sources": [],
            }

        context = _format_video_context(docs)
        messages = [
            SystemMessage(content=VIDEO_SYSTEM_PROMPT.format(context=context)),
            HumanMessage(content=query),
        ]
        response = self._llm.invoke(messages)

        sources = [
            {
                "timestamp": doc.metadata.get("timestamp", 0.0),
                "timestamp_str": doc.metadata.get("timestamp_str", "00:00"),
                "frame_path": doc.metadata.get("frame_path"),
                "video_name": doc.metadata.get("video_name", doc.metadata.get("source", "")),
                "excerpt": doc.page_content,
                "type": doc.metadata.get("type", "transcript"),
            }
            for doc in docs
        ]
        sources.sort(key=lambda s: s["timestamp"])

        return {"answer": response.content, "sources": sources}
