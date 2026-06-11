import pytest
from fastapi.testclient import TestClient
from app.api import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture
def short_text():
    return (
        "Artificial Intelligence is a branch of computer science that builds "
        "systems capable of performing tasks that typically require human intelligence, "
        "such as reasoning, learning, and problem-solving."
    )


@pytest.fixture
def long_text():
    para = (
        "Machine learning enables systems to learn from data automatically. "
        "Deep learning uses multi-layered neural networks for complex pattern recognition. "
        "Natural language processing allows computers to understand human language. "
        "Computer vision enables machines to interpret visual information accurately. "
        "Reinforcement learning trains agents through reward and penalty signals. "
    )
    return (para * 35).strip()


@pytest.fixture
def sample_txt_file(tmp_path):
    f = tmp_path / "test_doc.txt"
    f.write_text(
        "This document covers artificial intelligence and its subfields. "
        "Machine learning and deep learning are two of the most important areas. "
        "Natural language processing and computer vision are widely applied today.",
        encoding="utf-8",
    )
    return f