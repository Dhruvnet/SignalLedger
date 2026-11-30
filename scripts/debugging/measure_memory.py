import os
import psutil

proc = psutil.Process(os.getpid())

def rss(label):
    print(f"{label:45s} {proc.memory_info().rss / 1024**2:8.0f} MB")

rss("python start")

import torch  # noqa: E402
rss("after import torch")

from findocgpt.ingestion.embedder import SentenceTransformerEmbedder  # noqa: E402
embedder = SentenceTransformerEmbedder()
rss("embedder constructed")
embedder.embed_documents(["warm up sentence for memory test"])
rss("embedder warmed (weights loaded)")

from findocgpt.retrieval.rerank import CrossEncoderReranker  # noqa: E402
reranker = CrossEncoderReranker()
rss("reranker constructed")

from findocgpt.storage.bm25_store import BM25Store  # noqa: E402
bm25 = BM25Store()
rss("BM25Store loaded (JSON in RAM)")