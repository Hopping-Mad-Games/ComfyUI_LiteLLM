# Offline validation

Use a fresh Python 3.12 virtual environment in the project root.

```sh
python -m pip install -r requirements-test.txt
python run_tests.py
```

The runner loads real NumPy before the lightweight dependency stubs, blocks outbound socket connections and invokes pytest. It covers registration and message handling, cache persistence, agent execution, workspace safety and embedding shape checks alongside structural tests. Files that contact services, require model downloads or perform work at import are excluded from discovery. Review those standalone scripts before any separate integration run. The offline suite does not require credentials.

## Real CPU integration test

Use an isolated checkout of ComfyUI with this repository in `custom_nodes/ComfyUI_LiteLLM`. Install the host requirements with CPU PyTorch and the addon's core requirements in the same Python environment. No provider credentials are needed. Use a disposable workspace because ComfyUI saves prompt history and the tests create cache entries and an HTML preview.

This test was developed with Python 3.12, ComfyUI 0.49.0 (3345662), LiteLLM 1.114.2 and [SmolLM2-135M-Instruct Q4_K_M](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/blob/09816acd5d99df7be770d85ea30822623dab342c/SmolLM2-135M-Instruct-Q4_K_M.gguf). Download that GGUF and run each server in a separate terminal from the ComfyUI root. Adjust the model path if needed.

```sh
llama-server -m SmolLM2-135M-Instruct-Q4_K_M.gguf -ngl 0 --device none --host 127.0.0.1 --port 18348 -t 2 -c 2048 -np 1 -a smol --no-webui --metrics
```

```sh
LITELLM_LOCAL_MODEL_COST_MAP=True python main.py --cpu --offline --cache-none --disable-auto-launch --listen 127.0.0.1 --port 18347
```

Once both servers are listening, run `python custom_nodes/ComfyUI_LiteLLM/tests/local_integration.py` from the ComfyUI root. Keep the model server idle otherwise. The script queues actual graphs and reads ComfyUI history. It checks message display, sandbox headers, link parsing, both completion nodes and a two-iteration agent. A fresh prompt must increase the llama.cpp token counter. Repeating it must return identical output without increasing that counter. Disabling the host cache isolates the addon's cache. Stop both servers afterward.

The test checks execution and cache behavior. It does not measure answer quality or run the optional LightRAG stack.
