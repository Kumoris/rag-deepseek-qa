import os

import pytest

from app.core.config import Settings
from app.services.deepseek_service import chat_completion


@pytest.mark.skipif(
    os.environ.get("RUN_DEEPSEEK_SMOKE_TEST") != "1",
    reason="Set RUN_DEEPSEEK_SMOKE_TEST=1 to call the real DeepSeek API.",
)
def test_deepseek_smoke():
    settings = Settings(deepseek_api_key=os.environ.get("DEEPSEEK_API_KEY"))

    result = chat_completion(
        [{"role": "user", "content": "请只回答 OK"}],
        settings=settings,
        thinking_type="disabled",
        max_tokens=64,
        temperature=0.0,
    )

    assert isinstance(result.content, str)
    assert result.content.strip()
    assert not hasattr(result, "reasoning_content")
