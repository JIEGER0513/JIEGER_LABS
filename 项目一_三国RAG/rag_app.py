"""三国人物 RAG 应用：知识图谱 + TF-IDF + BGE Embedding + RRF 混合检索 + 智谱 GLM。"""

from __future__ import annotations

import argparse
import os
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import faiss
import networkx as nx
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoModel, AutoTokenizer


PROJECT_ROOT = Path(__file__).resolve().parent
KG_PATH = PROJECT_ROOT / "data" / "group1" / "kg.csv"
DOCS_PATH = PROJECT_ROOT / "data" / "group1" / "docs.txt"
DEFAULT_EMBEDDING_MODEL = PROJECT_ROOT / "models" / "bge-small-zh-v1.5"
BGE_QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："


@dataclass(frozen=True)
class RetrievalHit:
    chunk_id: int
    text: str
    score: float


def split_text(text: str, chunk_size: int = 150, overlap: int = 20) -> list[str]:
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("chunk_size 必须大于 overlap，且 overlap 不能为负")
    if not text:
        return []
    chunks: list[str] = []
    start = 0
    while start < len(text):
        chunk = text[start : start + chunk_size].strip()
        if chunk:
            chunks.append(chunk)
        if start + chunk_size >= len(text):
            break
        start += chunk_size - overlap
    return chunks


def build_chunks(raw_text: str, chunk_size: int = 150, overlap: int = 20) -> list[dict]:
    paragraphs = [p.strip() for p in raw_text.split("\n\n") if p.strip()]
    chunks: list[dict] = []
    for paragraph_id, paragraph in enumerate(paragraphs):
        for chunk in split_text(paragraph, chunk_size=chunk_size, overlap=overlap):
            chunks.append(
                {
                    "id": len(chunks),
                    "paragraph_id": paragraph_id,
                    "text": chunk,
                }
            )
    return chunks


def load_knowledge_graph(path: Path = KG_PATH) -> nx.MultiDiGraph:
    kg_df = pd.read_csv(path, encoding="gbk")
    required_columns = {"head", "relation", "tail"}
    missing = required_columns - set(kg_df.columns)
    if missing:
        raise ValueError(f"kg.csv 缺少列: {sorted(missing)}")
    graph = nx.MultiDiGraph()
    for row in kg_df.itertuples(index=False):
        graph.add_edge(row.head, row.tail, relation=row.relation)
    return graph


def get_entity_info(entity: str, graph: nx.MultiDiGraph) -> str:
    if entity not in graph.nodes:
        return f"实体【{entity}】不存在于知识图谱中"
    lines: list[str] = []
    for head, tail, data in graph.out_edges(entity, data=True):
        lines.append(f"{head} 的 {data['relation']} 是 {tail}")
    for head, tail, data in graph.in_edges(entity, data=True):
        lines.append(f"{head} 的 {data['relation']} 是 {tail}")
    return "\n".join(lines) if lines else "该实体无关联信息"


def extract_entities(question: str, graph: nx.MultiDiGraph) -> list[str]:
    return [node for node in graph.nodes if str(node) in question]


class TfidfRetriever:
    def __init__(self, chunks: Sequence[dict]):
        self.texts = [chunk["text"] for chunk in chunks]
        self.vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(1, 2))
        matrix = self.vectorizer.fit_transform(self.texts).toarray().astype("float32")
        faiss.normalize_L2(matrix)
        self.index = faiss.IndexFlatIP(matrix.shape[1])
        self.index.add(matrix)

    def search(self, query: str, top_k: int = 3) -> list[RetrievalHit]:
        query_vector = self.vectorizer.transform([query]).toarray().astype("float32")
        faiss.normalize_L2(query_vector)
        k = min(top_k, len(self.texts))
        scores, ids = self.index.search(query_vector, k)
        return [
            RetrievalHit(chunk_id=int(i), text=self.texts[int(i)], score=float(s))
            for i, s in zip(ids[0], scores[0])
            if int(i) >= 0
        ]


class EmbeddingRetriever:
    def __init__(self, chunks: Sequence[dict], model_path: Path = DEFAULT_EMBEDDING_MODEL):
        self.texts = [chunk["text"] for chunk in chunks]
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"未找到 Embedding 模型目录: {self.model_path}，请先按 README 下载 bge-small-zh-v1.5"
            )
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path, local_files_only=True)
        self.model = AutoModel.from_pretrained(self.model_path, local_files_only=True).to(self.device)
        self.model.eval()
        matrix = self._encode(self.texts, is_query=False)
        self.index = faiss.IndexFlatIP(matrix.shape[1])
        self.index.add(matrix)

    @torch.no_grad()
    def _encode(self, texts: Sequence[str], is_query: bool, batch_size: int = 32) -> np.ndarray:
        raw_texts = list(texts)
        if is_query:
            raw_texts = [f"{BGE_QUERY_INSTRUCTION}{text}" for text in raw_texts]
        all_embeddings: list[np.ndarray] = []
        for start in range(0, len(raw_texts), batch_size):
            batch = raw_texts[start : start + batch_size]
            encoded = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            ).to(self.device)
            outputs = self.model(**encoded)
            embeddings = outputs.last_hidden_state[:, 0]
            embeddings = F.normalize(embeddings, p=2, dim=-1)
            all_embeddings.append(embeddings.cpu().numpy().astype("float32"))
        return np.vstack(all_embeddings)

    def search(self, query: str, top_k: int = 3) -> list[RetrievalHit]:
        query_vector = self._encode([query], is_query=True)
        k = min(top_k, len(self.texts))
        scores, ids = self.index.search(query_vector, k)
        return [
            RetrievalHit(chunk_id=int(i), text=self.texts[int(i)], score=float(s))
            for i, s in zip(ids[0], scores[0])
            if int(i) >= 0
        ]


class HybridRetriever:
    def __init__(self, retrievers: Sequence[object], chunk_texts: Sequence[str], rrf_k: int = 60):
        self.retrievers = list(retrievers)
        self.chunk_texts = list(chunk_texts)
        self.rrf_k = rrf_k

    def search(self, query: str, top_k: int = 3) -> list[RetrievalHit]:
        candidate_k = max(top_k * 3, 10)
        fused: dict[int, float] = {}
        for retriever in self.retrievers:
            hits = retriever.search(query, top_k=candidate_k)
            for rank, hit in enumerate(hits, start=1):
                fused[hit.chunk_id] = fused.get(hit.chunk_id, 0.0) + 1.0 / (self.rrf_k + rank)
        ranked = sorted(fused.items(), key=lambda item: item[1], reverse=True)[:top_k]
        return [
            RetrievalHit(chunk_id=chunk_id, text=self.chunk_texts[chunk_id], score=score)
            for chunk_id, score in ranked
        ]


class RAGApp:
    def __init__(
        self,
        embedding_model_path: Path = DEFAULT_EMBEDDING_MODEL,
        use_embedding: bool = True,
        chunk_size: int = 150,
        overlap: int = 20,
        rrf_k: int = 60,
    ):
        raw_text = DOCS_PATH.read_text(encoding="utf-8", errors="ignore")
        self.chunks = build_chunks(raw_text, chunk_size=chunk_size, overlap=overlap)
        if not self.chunks:
            raise ValueError(f"文档为空或无法切分: {DOCS_PATH}")
        self.kg = load_knowledge_graph()
        self.retrievers: dict[str, object] = {
            "tfidf": TfidfRetriever(self.chunks),
        }
        self.embedding_error: str | None = None
        if use_embedding:
            try:
                embedding_retriever = EmbeddingRetriever(self.chunks, embedding_model_path)
                self.retrievers["embedding"] = embedding_retriever
                self.retrievers["hybrid"] = HybridRetriever(
                    [self.retrievers["tfidf"], embedding_retriever],
                    [chunk["text"] for chunk in self.chunks],
                    rrf_k=rrf_k,
                )
            except Exception as exc:
                self.embedding_error = f"{type(exc).__name__}: {exc}"
                warnings.warn(f"Embedding 检索不可用，已回退为 TF-IDF: {self.embedding_error}", stacklevel=2)
        self._client = None
        self.chat_model = os.getenv("ZHIPU_CHAT_MODEL", "glm-4-flash")

    @property
    def available_methods(self) -> list[str]:
        return list(self.retrievers)

    def retrieve(self, question: str, method: str = "tfidf", top_k: int = 3) -> list[RetrievalHit]:
        if method not in self.retrievers:
            raise ValueError(f"检索方式 {method!r} 不可用，可选：{self.available_methods}")
        return self.retrievers[method].search(question, top_k=top_k)

    def get_context(
        self,
        question: str,
        method: str = "hybrid",
        use_kg: bool = True,
        top_k: int = 3,
    ) -> tuple[str, list[RetrievalHit]]:
        contexts: list[str] = []
        if use_kg:
            for entity in extract_entities(question, self.kg):
                contexts.append(f"【知识图谱信息 · {entity}】\n{get_entity_info(entity, self.kg)}")
        hits = self.retrieve(question, method=method, top_k=top_k)
        for hit in hits:
            contexts.append(f"【文档片段 #{hit.chunk_id} · 分数 {hit.score:.4f}】\n{hit.text}")
        return "\n\n".join(contexts) if contexts else "(无相关信息)", hits

    def chat_llm(
        self,
        prompt: str,
        system: str | None = None,
        temperature: float = 0.3,
        max_tokens: int | None = None,
    ) -> str:
        api_key = os.getenv("ZHIPUAI_API_KEY", "")
        if not api_key:
            raise RuntimeError("请先设置环境变量 ZHIPUAI_API_KEY 后再调用大模型")
        if self._client is None:
            from zhipuai import ZhipuAI

            self._client = ZhipuAI(api_key=api_key)
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        request = {
            "model": self.chat_model,
            "messages": messages,
            "temperature": temperature,
        }
        if max_tokens is not None:
            request["max_tokens"] = max_tokens
        response = self._client.chat.completions.create(**request)
        return response.choices[0].message.content or ""

    def rag_answer(
        self,
        question: str,
        method: str = "hybrid",
        use_kg: bool = True,
        top_k: int = 3,
        temperature: float = 0.3,
        max_tokens: int | None = None,
    ) -> tuple[str, str]:
        context, _ = self.get_context(question, method=method, use_kg=use_kg, top_k=top_k)
        system_prompt = (
            "你是一个专业的问答助手。请严格根据下面提供的参考信息回答问题。\n"
            "- 如果参考信息中含有与问题相关的内容，即使措辞与问题不完全相同"
            "（例如问题说“三请”，资料写“三顾”），也应根据参考信息给出简洁、明确的答案。\n"
            "- 只有当参考信息完全没有相关内容时，才回答“根据已有资料无法确定”。\n"
            "- 不要编造任何不在参考信息中的内容。"
        )
        user_prompt = f"参考信息：\n{context}\n\n问题：{question}\n\n请回答："
        return (
            self.chat_llm(
                user_prompt,
                system=system_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
            ),
            context,
        )

    def demo_modes(self) -> list[str]:
        modes = ["纯 LLM", "TF-IDF RAG"]
        if "embedding" in self.retrievers:
            modes.append("向量 RAG")
        if "hybrid" in self.retrievers:
            modes.append("KG+混合 RAG")
        return modes

    def answer_for_demo(self, question: str, mode: str) -> str:
        if mode == "纯 LLM":
            return self.chat_llm(question)
        if mode == "TF-IDF RAG":
            return self.rag_answer(question, method="tfidf", use_kg=False)[0]
        if mode == "向量 RAG":
            return self.rag_answer(question, method="embedding", use_kg=False)[0]
        if mode == "KG+混合 RAG":
            return self.rag_answer(question, method="hybrid", use_kg=True)[0]
        raise ValueError(f"未知模式: {mode}")

    def launch_demo(self) -> None:
        import gradio as gr

        modes = self.demo_modes()
        default_mode = modes[-1] if modes else "TF-IDF RAG"
        gr.Interface(
            fn=self.answer_for_demo,
            inputs=[
                gr.Textbox(label="输入问题", placeholder="例如：关羽的武器是什么？"),
                gr.Radio(choices=modes, value=default_mode, label="问答模式"),
            ],
            outputs=gr.Textbox(label="回答"),
            title="三国人物智能问答系统",
            description="知识图谱 + TF-IDF + BGE Embedding + RRF 混合检索 + 智谱 GLM",
        ).launch(share=False)


def export_kg_html(output_path: Path = PROJECT_ROOT / "kg.html") -> Path:
    from pyvis.network import Network

    graph = load_knowledge_graph()
    network = Network(
        notebook=True,
        height="500px",
        width="100%",
        directed=True,
        cdn_resources="in_line",
    )
    for node in graph.nodes():
        network.add_node(node, label=str(node))
    for source, target, data in graph.edges(data=True):
        network.add_edge(source, target, label=data["relation"])
    output_path.write_text(network.generate_html(notebook=True), encoding="utf-8")
    return output_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="三国人物 RAG 应用")
    parser.add_argument("--query", help="输入问题")
    parser.add_argument(
        "--method",
        choices=["tfidf", "embedding", "hybrid"],
        default="tfidf",
        help="检索方式，默认 tfidf；生成回答建议用 hybrid",
    )
    parser.add_argument("--top-k", type=int, default=3, help="检索返回的文档片段数")
    parser.add_argument("--retrieve-only", action="store_true", help="只检索，不调用大模型")
    parser.add_argument("--no-kg", action="store_true", help="生成回答时不使用知识图谱上下文")
    parser.add_argument("--demo", action="store_true", help="启动 Gradio 演示")
    parser.add_argument("--export-kg", action="store_true", help="重新生成 kg.html")
    parser.add_argument("--no-embedding", action="store_true", help="禁用 Embedding，仅用 TF-IDF")
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.export_kg:
        output_path = export_kg_html()
        print(f"知识图谱已导出: {output_path}")
        if not args.query and not args.demo:
            return 0

    if not args.query and not args.demo:
        parser.print_help()
        return 0

    app = RAGApp(use_embedding=not args.no_embedding)
    print(f"文档片段数: {len(app.chunks)} | 知识图谱实体数: {app.kg.number_of_nodes()} | 可用检索: {app.available_methods}")
    if app.embedding_error:
        print(f"Embedding 不可用: {app.embedding_error}")

    if args.demo:
        app.launch_demo()
        return 0

    if args.query:
        if args.retrieve_only:
            hits = app.retrieve(args.query, method=args.method, top_k=args.top_k)
            for rank, hit in enumerate(hits, start=1):
                print(f"\n[{rank}] chunk #{hit.chunk_id} score={hit.score:.4f}\n{hit.text}")
            return 0
        answer, _ = app.rag_answer(
            args.query,
            method=args.method,
            use_kg=not args.no_kg,
            top_k=args.top_k,
        )
        print(answer)
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
