from types import SimpleNamespace
import pytest
from app.services import agent as agent_module
async def test_run_rag_agent_missing_api_key(monkeypatch):
    fake_settings = SimpleNamespace(llm_api_key="", llm_base_url="http://fake", llm_model="fake-model")
    monkeypatch.setattr(agent_module, "get_settings", lambda: fake_settings)

    with pytest.raises(RuntimeError):
        await agent_module.run_rag_agent(db=None, question="你好")
async def test_run_rag_agent_tool_call_flow(monkeypatch):
    fake_tool_call = SimpleNamespace(
        id="call_1",
        function=SimpleNamespace(name="list_documents", arguments="{}"),
    )
    msg_step1 = SimpleNamespace(content="", tool_calls=[fake_tool_call])
    msg_step2 = SimpleNamespace(content="知识库里共有 1 篇文档：test.pdf", tool_calls=None)
    class FakeClient:
        def __init__(self,script):
            self.script = list(script)
            self.chat = SimpleNamespace(completions=self)
        async def create(self, **kwargs):
            msg = self.script.pop(0)
            return SimpleNamespace(choices=[SimpleNamespace(message=msg)])

    async def fake_list_docs(db):
        return "ID=1 | 文件名=test.pdf | 页数=3"
    fake_settings = SimpleNamespace(
        llm_api_key="sk-test",
        llm_base_url="http://fake",
        llm_model="fake-model",
    )
    fake_client = FakeClient([msg_step1, msg_step2])
    monkeypatch.setattr(agent_module, "get_settings", lambda: fake_settings)
    monkeypatch.setattr(agent_module, "AsyncOpenAI", lambda **kwargs: fake_client)
    monkeypatch.setattr(agent_module, "tool_list_documents", fake_list_docs)
    result = await agent_module.run_rag_agent(db=None, question="库里有哪些文档？")
    assert result.answer == "知识库里共有 1 篇文档：test.pdf"

    assert len(result.steps) == 1

    assert result.steps[0].tool_name == "list_documents"

    assert "test.pdf" in result.steps[0].result_preview