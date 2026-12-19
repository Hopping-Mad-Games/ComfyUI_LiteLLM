# ComfyUI_LiteLLM

Build message histories, call language models through LiteLLM, and connect completions to agents and optional document retrieval in ComfyUI.

## Install and try a key-free workflow

1. Clone this project into ComfyUI's `custom_nodes` directory. Use the Python environment that runs ComfyUI, which already supplies PyTorch.
2. From the cloned directory run `python -m pip install -r requirements.txt`, then restart ComfyUI.
3. Add `LiteLLMMessage` with role **user** and content **Hello**. Connect its message output to `ShowLastMessage` and queue the graph. Expect **USER** followed by **Hello**. This path uses no model, network call or API key.

The two handlers are exercised by [the offline tests](tests/test_regressions.py). Core dependencies were installed separately with Python 3.12 and LiteLLM 1.114.2. The [local integration test](tests/README.md#real-cpu-integration-test) runs real graphs with ComfyUI 0.49.0 and a CPU llama.cpp server. Other host versions, GPU execution and remote providers require separate checks. See [test setup](tests/README.md).

## Nodes

- `LiteLLMModelProvider`: Selects LiteLLM-supported models for use in other nodes
- `LiteLLMCompletion`: Generates completions using any LiteLLM-supported model
- `LiteLLMCompletionPrePend`: Similar to LiteLLMCompletion but with a pre-pended prompt
- `LiteLLMCompletionListOfPrompts`: Generates completions for a list of prompts
- `CreateReflectionFilter` and `FirstCodeBlockReflectionFilter`: Creates reflection filters for use with `LiteLLMCompletionWithReflectionFilter`
- `LiteLLMCompletionWithReflectionFilter`: Generates completions with a reflection filter
- `LiteLLMCompletionProvider`: Provides a completion function for use in other nodes
- `LiteLLMMessage`: Creates LiteLLM messages
- `ShowLastMessage` and `ShowMessages`: Display message content in the UI
- `ListToMessages` and `MessagesToList`: Convert between list and message formats
- `AppendMessages`: Combine multiple message sets
- `MessagesToText` and `TextToMessages`: Convert between text and message formats
- `LLLMInterpretUrl`: Fetch and process content from URLs

For a model-backed workflow connect a provider to a completion node and supply a prompt. Check the provider's supported parameters, pricing and retention policy before queueing.

## Optional retrieval

Install Git and run `python -m pip install -r requirements-rag.txt` in a separate test installation of ComfyUI first. This adds a pinned LightRAG fork, Sentence Transformers and their dependencies. Restart ComfyUI and connect a LiteLLM completion provider to the document processor's required `override_callable`. Connect its graph to the query node. This integration remains experimental.

- Choose a dedicated empty workspace. Existing marked workspaces are reused. The processor refuses nonempty unmarked directories. Back up existing indexes and use a fresh directory when changing the embedding model or dimension.
- Local embeddings default to `sentence-transformers/all-MiniLM-L6-v2` and 384 dimensions. The initial download needs network access. Custom model code is disabled. Enter a compatible model and dimension when using LiteLLM or OpenAI embeddings. The legacy `same_as_llm` choice requires a callable that returns one numeric vector per input text. Text completions cannot serve as vectors.
- Errors and invalid vector shapes stop indexing. No synthetic embeddings are generated.

## Privacy and trust

- Use environment variables for credentials. Some helpers also read a local `.env`. Keep credentials out of configuration, node fields, saved graphs, screenshots and version control.
- Remote providers may receive prompts, images, document excerpts and history, even with local embeddings. Remote embedding providers also receive input text. A graph can incur multiple charges, especially inside an agent loop.
- Completion reuse and agent persistence are opt-in. Cache files contain plaintext results and may include prompts. The agent bypasses persistence for dynamic memory and recursion callbacks. LightRAG maintains its own workspace and optional LLM cache. Restrict access to the configured temporary directory and indexes. Disabling caching leaves existing files intact.
- Use trusted URLs and workflows. HTML previews are sandboxed and restrict scripts and external resources. Server links are temporary and should be treated as accessible to anyone with the link and server access. Stored pages are pruned to the newest 32.
- Schema text accepts a single `UserModel` class with primitive typed fields and literal defaults or `Field` metadata. Use a trusted `data_model` connection for advanced schemas.

## License

Copyright © 2024–2026 Hopping Mad Games, LLC. Released under the [MIT License](LICENSE).
