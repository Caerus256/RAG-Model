"""A keyword-only embedding that needs no API key.

Each text becomes a bag-of-words vector, so two texts are close only when they
share words. The evaluation uses it as a baseline to compare the real
embedding model against, and the tests use it to stay off the network.
"""

import re
import zlib

from langchain_core.embeddings import Embeddings


class WordHashEmbeddings(Embeddings):
    size = 512

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.size
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            vector[zlib.crc32(word.encode()) % self.size] += 1.0
        if not any(vector):
            vector[0] = 1.0
        return vector

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)
