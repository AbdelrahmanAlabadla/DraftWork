from __future__ import annotations

import pytest

from tests.offline_provider_guard import install


@pytest.fixture(autouse=True, scope="session")
def isolate_legacy_exam_store(tmp_path_factory):
    from app.api import exam_store

    directory = str(tmp_path_factory.mktemp("legacy-exams"))
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("LEGACY_EXAM_DIR", directory)
        patch.setattr(exam_store, "LEGACY_EXAM_DIR", directory)
        yield


@pytest.fixture(autouse=True)
def block_unmocked_llm_providers(monkeypatch):
    """Offline pytest is fail-closed; individual mocks may override the guard."""
    install(monkeypatch)


@pytest.fixture
def offline_routed_clients(monkeypatch, block_unmocked_llm_providers):
    """Allow real routing and client setup when a test mocks the response."""
    from app import config
    from app.llm import deepseek

    monkeypatch.setattr(config, "OPENAI_API_KEY", "offline-test-placeholder")
    monkeypatch.setattr(deepseek, "DEEPSEEK_API_KEY", "offline-test-placeholder")
