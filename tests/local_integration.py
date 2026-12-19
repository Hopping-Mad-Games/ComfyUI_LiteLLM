"""Exercise isolated ComfyUI and llama.cpp servers. See tests/README.md."""
import json
import time
import uuid

import requests


COMFY = "http://127.0.0.1:18347"
LLAMA = "http://127.0.0.1:18348"
http = requests.Session()
http.trust_env = False


def node(name, **inputs):
    return {"class_type": name, "inputs": inputs}


def queue(graph):
    response = http.post(COMFY + "/prompt", json={"prompt": graph}, timeout=15)
    if not response.ok:
        raise RuntimeError(response.json().get("node_errors", response.status_code))
    prompt_id = response.json()["prompt_id"]
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        result = http.get(COMFY + "/history/" + prompt_id, timeout=10)
        result.raise_for_status()
        record = result.json().get(prompt_id)
        if record:
            if not record["status"]["completed"]:
                raise RuntimeError(f"Execution failed. Check ComfyUI history for {prompt_id}")
            return record["outputs"]["3"]["string"][0].strip()
        time.sleep(0.2)
    raise TimeoutError(prompt_id)


def tokens():
    response = http.get(LLAMA + "/metrics", timeout=5)
    response.raise_for_status()
    for line in response.text.splitlines():
        if line.startswith("llamacpp:tokens_predicted_total "):
            return float(line.split()[1])
    raise RuntimeError("Start llama-server with --metrics")


def check_html():
    html = '<a href="/example">Example</a>'
    path = queue({"3": node("HTMLServerLink", html_content=html)})
    assert path.startswith("/lite-html/"), path
    page = http.get(COMFY + path, timeout=5)
    page.raise_for_status()
    assert "sandbox" in page.headers["Content-Security-Policy"]
    result = queue({
        "1": node("LLLMInterpretUrl", url=COMFY + path, get_what="links"),
        "3": node("HTMLRenderer", html_content=["1", 0], iframe_height="200px", iframe_width="100%"),
    })
    assert json.loads(result) == [["Example", "/example"]], result
    print("PASS sandbox header and link extraction")


def check_generation(kind):
    # A unique prompt ensures that each first request misses the persistent cache.
    inputs = dict(model=["1", 0], max_tokens=16, temperature=0.1, top_p=1.0,
                  frequency_penalty=0.0, presence_penalty=0.0, reasoning_effort="low",
                  prompt=f"Exercise {uuid.uuid4().hex[:10]}. Complete the sentence. The sky is blue and grass is")
    if kind != "LiteLLMCompletion":
        inputs.update(task="completion")
    if kind == "AgentNode":
        inputs.update(use_last_response=True, max_iterations=2)
    else:
        inputs.update(use_cached_response=True)
    graph = {
        "1": node("LiteLLMCustomEndpointProvider", api_base=LLAMA + "/v1",
                  model_name="smol", api_key="local-placeholder", provider="openai", max_retries=0),
        "2": node(kind, **inputs),
        "3": node("ShowLastMessage", messages=["2", 1]),
    }
    before = tokens()
    first = queue(graph)
    after = tokens()
    assert first.startswith("ASSISTANT:") and first.partition(":")[2].strip()
    assert after > before, "No local generation detected"
    second = queue(graph)
    assert first == second and tokens() == after, "Cache replay failed"
    print(f"PASS {kind} generated {after - before:g} tokens and replayed without generation")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without Python optimization so assertions are enabled")
    tokens()
    message = queue({
        "1": node("LiteLLMMessage", role="user", content="Hello"),
        "3": node("ShowLastMessage", messages=["1", 0]),
    })
    assert message == "USER:\nHello"
    print("PASS message display")
    check_html()
    for kind in ("LiteLLMCompletion", "LitellmCompletionV2", "AgentNode"):
        check_generation(kind)
