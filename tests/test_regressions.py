import asyncio
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock
import pytest
import numpy as np
import litellmnodes as nodes
from agents.nodes import AgentNode
from utils.hash_utils import get_input_hash


def test_agent_cache(tmp_path, monkeypatch):
    agent = AgentNode()
    monkeypatch.setattr(agent, "get_cache_dir", lambda: tmp_path)
    data = dict(messages=[], completion="ok", completion_list=["ok"], messages_results=[])
    asyncio.run(agent.save_response("test", dict(data, model="private")))
    assert asyncio.run(agent.load_response("test")) == data
    (tmp_path / "test.json").write_text("incomplete")
    assert asyncio.run(agent.load_response("test")) is None


def test_completion_cache(tmp_path, monkeypatch):
    monkeypatch.setitem(nodes.config.config_settings, "tmp_dir", str(tmp_path))
    message = SimpleNamespace(content="example", role="assistant")
    provider = MagicMock(return_value=SimpleNamespace(choices=[SimpleNamespace(message=message)]))
    node = nodes.LitellmCompletionV2()
    monkeypatch.setattr(node, "litellm_completion_v2_inner", provider)
    args = dict(model="fixture", task="completion", prompt="hello")
    node.handler(**args)
    assert not list(tmp_path.iterdir())
    first = node.handler(**args, use_cached_response=True)
    second = node.handler(**args, use_cached_response=True)
    assert first[:4] == second[:4]
    assert provider.call_count == 2


def test_image_content():
    assert get_input_hash(image=np.array([1, 0])) != get_input_hash(image=np.array([0, 1]))


def test_workspace_and_embeddings(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "lightrag.utils", SimpleNamespace(EmbeddingFunc=lambda **kw: kw["func"]))
    from comfyui_lightrag.lightrag_nodes import DocumentProcessorNode
    process = DocumentProcessorNode().process_document
    sentinel = tmp_path / "keep"
    sentinel.write_text("safe")
    with pytest.raises(ValueError, match="override_callable"):
        process(working_dir=str(tmp_path))
    args = dict(override_callable=lambda prompt: "answer", embedding_provider="same_as_llm",
                embedding_callable=lambda texts: [[1, 2]], embedding_dimension=2)
    with pytest.raises(ValueError, match="empty directory"):
        process(working_dir=str(tmp_path), **args)
    assert sentinel.read_text() == "safe"
    process(working_dir=str(tmp_path / "new"), **args)
    encode = sys.modules["lightrag"].LightRAG.call_args.kwargs["embedding_func"]
    assert asyncio.run(encode(["one"])).tolist() == [[1, 2]]
    with pytest.raises(ValueError, match="shape"):
        asyncio.run(encode(["one", "two"]))


def test_message_workflow():
    registry = nodes.NODE_CLASS_MAPPINGS
    messages, = registry["LiteLLMMessage"]().handler(content="Hello", role="user")
    output = registry["ShowLastMessage"]().handler(messages=messages)
    assert output["ui"]["string"][0].strip() == "USER:\nHello"


def test_schema_fields_only():
    node = nodes.AddDataModelToLLLm()
    assert node.restricted_exec("class UserModel(BaseModel):\n    count: int").__name__ == "UserModel"
    with pytest.raises(ValueError):
        node.restricted_exec("class UserModel(BaseModel):\n    pass")


def test_agent_entrypoint(tmp_path, monkeypatch):
    agent = AgentNode()
    monkeypatch.setattr(agent, "get_cache_dir", lambda: tmp_path)
    provider = MagicMock(return_value=("fixture", [], "answer", ["answer"], "usage"))
    monkeypatch.setattr(agent, "base_handler", provider)
    args = dict(model="fixture", prompt="hello", max_iterations=2, use_last_response=True)
    first = agent.handler(**args)
    second = agent.handler(**args)
    assert list(second) == list(first)
    assert provider.call_count == 2


def test_caption_provider_does_not_share_prompts(monkeypatch):
    message = SimpleNamespace(content="example")
    provider = MagicMock(return_value=SimpleNamespace(choices=[SimpleNamespace(message=message)]))
    monkeypatch.setattr(nodes.litellm, "completion", provider)
    caption, = nodes.LiteLLMImageCaptioningProvider().handler(
        model={"model": "fixture", "kwargs": {}}, prompt="default")
    caption("first")
    caption()
    assert [call.kwargs["messages"][-1]["content"] for call in provider.call_args_list] == ["first", "default"]
    assert provider.call_args.kwargs["model"] == "fixture"


def test_comfy_agent_in_running_loop(monkeypatch, tmp_path):
    agent = AgentNode()
    assert "List_prompts" in agent.INPUT_TYPES()["optional"]
    monkeypatch.setattr(agent, "get_cache_dir", lambda: tmp_path)
    provider = MagicMock(return_value=("fixture", [], "answer", ["answer"], "usage"))
    monkeypatch.setattr(agent, "base_handler", provider)

    async def queue():
        run = getattr(agent, agent.FUNCTION)
        return await run(model="fixture", prompt="hello", use_last_response=True)

    assert asyncio.run(queue())[2] == asyncio.run(queue())[2] == "answer"
    assert provider.call_count == 1


def test_custom_endpoint_reaches_v1(monkeypatch, tmp_path):
    monkeypatch.setitem(nodes.config.config_settings, "tmp_dir", str(tmp_path))
    endpoint = "http://127.0.0.1:18348/v1"
    model, = nodes.LiteLLMCustomEndpointProvider().handler(
        model_name="smol", provider="openai", api_base=endpoint, api_key="local-placeholder")
    provider = MagicMock()
    monkeypatch.setattr(nodes.litellm, "completion", provider)
    nodes.LiteLLMCompletion().handler(model=model, prompt="hello")
    assert provider.call_args.kwargs["api_base"] == endpoint
    assert provider.call_args.kwargs["model"] == "openai/smol"
