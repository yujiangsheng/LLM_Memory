"""
外部记忆 - RAG (Retrieval-Augmented Generation)
================================================
提供基于文档的外部知识检索能力。

支持:
- 加载文本文件 (.txt / .md / .py / .json 等)
- 文档分块 (chunking)
- 基于嵌入的向量检索
- 文档管理 (增删查)
"""

import json
import logging
import os
import time
import torch
import torch.nn.functional as F
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Dict, Any, Callable

__all__ = ["ExternalMemory", "DocumentChunk"]

logger = logging.getLogger(__name__)


@dataclass
class DocumentChunk:
    """文档切片"""
    chunk_id: str
    content: str
    source: str  # 来源文件路径或名称
    chunk_index: int  # 在文档中的序号
    embedding: Optional[torch.Tensor] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def display(self) -> str:
        return f"[{self.source}#{self.chunk_index}] {self.content[:80]}..."


class ExternalMemory:
    """
    RAG 外部记忆模块

    功能:
    1. 接收文档并切分为 chunks
    2. 使用嵌入函数将 chunks 编码为向量
    3. 基于余弦相似度检索最相关的 chunks
    4. 支持动态增删文档
    """

    def __init__(
        self,
        storage_dir: str,
        chunk_size: int = 512,
        chunk_overlap: int = 64,
        max_chunks: int = 5000,
        device: Optional[torch.device] = None,
    ):
        self.storage_dir = storage_dir
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.max_chunks = max_chunks
        self.device = device or torch.device("cpu")

        self.chunks: List[DocumentChunk] = []
        self.sources: Dict[str, List[str]] = {}  # source_name -> [chunk_ids]

        # 缓存全量嵌入矩阵，避免每次 retrieve 重新 stack
        self._emb_matrix: Optional[torch.Tensor] = None
        self._emb_cache_valid = False

        os.makedirs(self.storage_dir, exist_ok=True)
        self._load_index()

        logger.info(
            f"外部记忆(RAG)初始化: chunks={len(self.chunks)}, "
            f"sources={len(self.sources)}, storage={self.storage_dir}"
        )

    # ── 文档加载 ──────────────────────────────────────────

    def add_document(
        self,
        text: str,
        source: str,
        embed_fn: Callable[[str], torch.Tensor],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> int:
        """
        添加文档: 切分 → 编码 → 存储

        Args:
            text: 文档全文
            source: 来源名 (如文件路径)
            embed_fn: 嵌入函数  text → Tensor[dim]
            metadata: 额外元数据

        Returns:
            新增的 chunk 数量
        """
        # 先删除同名旧文档 (覆盖更新)
        if source in self.sources:
            self.remove_source(source)

        raw_chunks = self._split_text(text)
        new_ids: List[str] = []

        for idx, chunk_text in enumerate(raw_chunks):
            cid = f"rag_{int(time.time()*1000)}_{len(self.chunks)+idx}"
            emb = embed_fn(chunk_text).detach().float()
            if emb.dim() == 2:
                emb = emb.squeeze(0)

            chunk = DocumentChunk(
                chunk_id=cid,
                content=chunk_text,
                source=source,
                chunk_index=idx,
                embedding=emb.cpu(),
                metadata=metadata or {},
            )
            self.chunks.append(chunk)
            new_ids.append(cid)

        self.sources[source] = new_ids
        self._invalidate_emb_cache()
        self._enforce_capacity()
        self._save_index()

        logger.info(f"RAG 文档添加: source={source}, chunks={len(new_ids)}")
        return len(new_ids)

    def add_file(
        self,
        file_path: str,
        embed_fn: Callable[[str], torch.Tensor],
        encoding: str = "utf-8",
    ) -> int:
        """从文件加载文档"""
        if not os.path.exists(file_path):
            logger.warning(f"文件不存在: {file_path}")
            return 0
        with open(file_path, "r", encoding=encoding) as f:
            text = f.read()
        source = os.path.basename(file_path)
        return self.add_document(text, source=source, embed_fn=embed_fn)

    def add_directory(
        self,
        dir_path: str,
        embed_fn: Callable[[str], torch.Tensor],
        extensions: Optional[List[str]] = None,
        encoding: str = "utf-8",
    ) -> int:
        """递归加载目录下的文档"""
        extensions = extensions or [".txt", ".md", ".py", ".json", ".csv"]
        total = 0
        for root, _, files in os.walk(dir_path):
            for fname in files:
                if any(fname.endswith(ext) for ext in extensions):
                    fpath = os.path.join(root, fname)
                    total += self.add_file(fpath, embed_fn=embed_fn, encoding=encoding)
        return total

    # ── 检索 ──────────────────────────────────────────────

    @torch.no_grad()
    def retrieve(
        self,
        query_embedding: torch.Tensor,
        top_k: int = 5,
        source_filter: Optional[str] = None,
        score_threshold: float = 0.25,
    ) -> List[Tuple[DocumentChunk, float]]:
        """
        向量检索最相关的 chunks

        Args:
            query_embedding: 查询向量
            top_k: 返回条数
            source_filter: 仅在指定来源中搜索
            score_threshold: 最低相似度阈值

        Returns:
            (chunk, similarity) 列表
        """
        # 筛选候选 chunks
        if source_filter:
            cids = set(self.sources.get(source_filter, []))
            candidates = [c for c in self.chunks if c.chunk_id in cids]
            if not candidates:
                return []
            embs = torch.stack([c.embedding for c in candidates])
        else:
            candidates = self.chunks
            embs = self._get_full_emb_matrix()

        if embs is None or not candidates:
            return []
        query = query_embedding.cpu().float()
        if query.dim() == 2:
            query = query.squeeze(0)

        # 维度对齐
        min_dim = min(query.shape[-1], embs.shape[-1])
        query = query[:min_dim]
        embs = embs[:, :min_dim]

        q_norm = F.normalize(query.unsqueeze(0), dim=-1)
        e_norm = F.normalize(embs, dim=-1)
        sims = torch.mm(q_norm, e_norm.t()).squeeze(0)  # [N]

        k = min(top_k, len(sims))
        top_scores, top_idx = torch.topk(sims, k)

        results = []
        for score, idx in zip(top_scores, top_idx):
            if score.item() >= score_threshold:
                results.append((candidates[idx.item()], score.item()))
        return results

    # ── 文档管理 ──────────────────────────────────────────

    def remove_source(self, source: str):
        """删除指定来源的所有 chunks"""
        cids = set(self.sources.pop(source, []))
        self.chunks = [c for c in self.chunks if c.chunk_id not in cids]
        self._invalidate_emb_cache()
        self._save_index()
        logger.info(f"RAG 来源删除: {source} ({len(cids)} chunks)")

    def list_sources(self) -> Dict[str, int]:
        """列出所有来源及其 chunk 数量"""
        return {src: len(ids) for src, ids in self.sources.items()}

    # ── 嵌入矩阵缓存 ────────────────────────────────────

    def _invalidate_emb_cache(self):
        """数据变更时作废缓存"""
        self._emb_matrix = None
        self._emb_cache_valid = False

    def _get_full_emb_matrix(self) -> Optional[torch.Tensor]:
        """获取/重建全量 chunks 的嵌入矩阵"""
        if self._emb_cache_valid and self._emb_matrix is not None:
            return self._emb_matrix
        if not self.chunks:
            self._emb_matrix = None
        else:
            self._emb_matrix = torch.stack([c.embedding for c in self.chunks])
        self._emb_cache_valid = True
        return self._emb_matrix

    # ── 内部方法 ──────────────────────────────────────────

    def _split_text(self, text: str) -> List[str]:
        """
        基于字符长度的滑动窗口分块

        策略: 先按 chunk_size 切分，然后尝试在句号/换行等
        自然边界处断开 (仅在后半段查找，避免过短切片)。
        相邻 chunk 有 chunk_overlap 字符的重叠，确保跨块信息不丢失。
        """
        chunks = []
        start = 0
        while start < len(text):
            end = start + self.chunk_size
            chunk = text[start:end]
            # 尝试在句号/换行处断开
            if end < len(text):
                for sep in ["\n\n", "\n", "。", ". ", "；", "; "]:
                    last = chunk.rfind(sep)
                    if last > self.chunk_size // 2:
                        chunk = chunk[: last + len(sep)]
                        end = start + len(chunk)
                        break
            chunk = chunk.strip()
            if chunk:
                chunks.append(chunk)
            start = end - self.chunk_overlap
        return chunks

    def _enforce_capacity(self):
        """强制容量上限，移除最旧的 chunks"""
        while len(self.chunks) > self.max_chunks:
            old = self.chunks.pop(0)
            src_ids = self.sources.get(old.source, [])
            if old.chunk_id in src_ids:
                src_ids.remove(old.chunk_id)

    def _save_index(self):
        """保存索引和嵌入"""
        idx_path = os.path.join(self.storage_dir, "rag_index.json")
        emb_path = os.path.join(self.storage_dir, "rag_embeddings.pt")

        index_data = []
        emb_dict = {}
        for c in self.chunks:
            index_data.append({
                "chunk_id": c.chunk_id,
                "content": c.content,
                "source": c.source,
                "chunk_index": c.chunk_index,
                "metadata": c.metadata,
            })
            if c.embedding is not None:
                emb_dict[c.chunk_id] = c.embedding.cpu()

        with open(idx_path, "w", encoding="utf-8") as f:
            json.dump({"sources": self.sources, "chunks": index_data}, f, ensure_ascii=False, indent=2)

        if emb_dict:
            torch.save(emb_dict, emb_path)

    def _load_index(self):
        """从磁盘加载索引"""
        idx_path = os.path.join(self.storage_dir, "rag_index.json")
        emb_path = os.path.join(self.storage_dir, "rag_embeddings.pt")

        if not os.path.exists(idx_path):
            return

        with open(idx_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.sources = data.get("sources", {})

        emb_dict = {}
        if os.path.exists(emb_path):
            emb_dict = torch.load(emb_path, map_location="cpu", weights_only=True)

        for item in data.get("chunks", []):
            chunk = DocumentChunk(
                chunk_id=item["chunk_id"],
                content=item["content"],
                source=item["source"],
                chunk_index=item["chunk_index"],
                embedding=emb_dict.get(item["chunk_id"]),
                metadata=item.get("metadata", {}),
            )
            self.chunks.append(chunk)

        logger.info(f"RAG 索引加载: {len(self.chunks)} chunks, {len(self.sources)} sources")

    def clear(self):
        """清空所有外部记忆"""
        self.chunks.clear()
        self.sources.clear()
        self._invalidate_emb_cache()
        self._save_index()
        logger.info("外部记忆(RAG)已清空")

    def get_stats(self) -> dict:
        return {
            "total_chunks": len(self.chunks),
            "sources": self.list_sources(),
            "num_sources": len(self.sources),
        }

    def __repr__(self):
        return f"ExternalMemory(chunks={len(self.chunks)}, sources={len(self.sources)})"
