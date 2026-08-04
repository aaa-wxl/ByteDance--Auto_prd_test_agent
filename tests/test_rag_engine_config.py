import os

from core import rag_engine


def test_rag_engine_uses_separate_vector_store_for_vision_embedding():
    assert rag_engine.DB_PATH.endswith(os.path.join("data", "vector_db_doubao_vision"))
