import os

# Tests run fully offline: toy embeddings, throwaway index.
os.environ["EMBEDDING_BACKEND"] = "hash"
os.environ["EMBEDDING_MODEL"] = "hash-512"
os.environ["CHROMA_DIR"] = ".chroma-test"
