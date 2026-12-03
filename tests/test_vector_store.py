import pytest
from src.indexing.vector_store import LocalVectorStore
def test_vector_store_initialization(tmp_path):
    test_db_dir = str(tmp_path / "chroma_db_test")
    vector_store = LocalVectorStore(persist_directory=test_db_dir)
    assert vector_store is not None
    assert vector_store.persist_directory == test_db_dir
