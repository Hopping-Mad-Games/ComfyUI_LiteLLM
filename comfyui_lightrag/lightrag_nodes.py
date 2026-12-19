# lightrag_nodes.py
from lightrag import LightRAG, QueryParam
from lightrag.utils import EmbeddingFunc
import numpy as np

# Try to import sentence transformers for local embeddings
try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False

from .lightrag_base import LightRAGBaseNode
import os


class LinuxMemoryDirectoryNode(LightRAGBaseNode):
    @staticmethod
    def INPUT_TYPES():
        return {
            "required": {
                "working_dir": ("STRING", {"default": "tmp"}),
            }
        }

    RETURN_TYPES = ("STRING",)
    FUNCTION = "get_linux_memory_dir"

    def get_linux_memory_dir(self, working_dir: str):
        import os
        import tempfile

        if os.access("/dev/shm", os.W_OK):
            target = f"/dev/shm/{working_dir}"
            # make sure the directory exists
            if not os.path.exists(target):
                os.mkdir(target)
            temp_dir = tempfile.mkdtemp(dir=target)
            return (temp_dir,)
        else:
            raise Exception("Linux memory directory not available")

class DocumentProcessorNode(LightRAGBaseNode):
    """
    LightRAG Document Processor Node for ComfyUI.

    This node processes documents using LightRAG with custom LiteLLM completion providers.
    It supports both custom LLM functions and custom embedding functions to avoid OpenAI API calls.

    IMPORTANT: You MUST connect a LiteLLMCompletionProvider to the override_callable input.
    The built-in OpenAI functions have been disabled to prevent unexpected API charges.

    Features:
    - Custom LLM completion via LiteLLM (any supported provider)
    - Local embedding models via Sentence Transformers (default: MiniLM)
    - Custom embedding via LiteLLM to avoid OpenAI embedding API calls
    - Automatic prompt formatting for LightRAG compatibility
    - Working directory management for incremental processing

    Required workflow:
    1. Connect a LiteLLMCompletionProvider node to the override_callable input (REQUIRED)
    2. For same_as_llm, supply a batch embedding callable returning vectors
    3. The provider's completion function will be automatically wrapped to work with LightRAG
    4. System prompts and conversation history will be combined into a single prompt
    5. Embeddings will use local MiniLM model by default (fast and high-quality)

    Example workflow:
    LiteLLMModelProvider -> LiteLLMCompletionProvider -> DocumentProcessorNode
    """

    @staticmethod
    def INPUT_TYPES():
        return {
            "required": {
                # a bigger text field
                "enable_llm_cache": ("BOOLEAN", {"default": False}),
                "override_callable": ("CALLABLE",),  # LiteLLMCompletionProvider function - REQUIRED to avoid OpenAI calls
            },
            "optional": {
                "document": ("STRING", {"default": None, "multiline": True}),
                "working_dir": ("STRING", {"default": "./tmp/lightrag"}),
                "chunk_token_size": ("INT", {"default": 1200, "min": 100, "max": 5000}),
                "chunk_overlap_token_size": ("INT", {"default": 100, "min": 0, "max": 500}),
                "llm_model_name": ("STRING", {"default": "meta-llama/Llama-3.2-1B-Instruct"}),
                "embedding_model": ("STRING", {"default": "sentence-transformers/all-MiniLM-L6-v2"}),
                "embedding_dimension": ("INT", {"default": 384, "min": 256, "max": 8192}),
                "embedding_provider": (["local", "openai", "litellm", "same_as_llm"], {"default": "local"}),
                "embedding_callable": ("CALLABLE", {"default": None}),
            }

        }

    RETURN_TYPES = ("LIGHTRAG",)
    FUNCTION = "process_document"

    def process_document(self,**kwargs):
        from pathlib import Path
        working_dir = kwargs.get("working_dir", "./tmp/lightrag")
        override_callable = kwargs.get("override_callable", None)

        chunk_token_size = kwargs.get("chunk_token_size", 1200)
        chunk_overlap_token_size = kwargs.get("chunk_overlap_token_size", 100)
        llm_model_name = kwargs.get("llm_model_name", "meta-llama/Llama-3.2-1B-Instruct")
        enable_llm_cache = kwargs.get("enable_llm_cache", False)
        document = kwargs.get("document", "")
        embedding_model = kwargs.get("embedding_model", "sentence-transformers/all-MiniLM-L6-v2")
        embedding_dimension = kwargs.get("embedding_dimension", 384)
        embedding_provider = kwargs.get("embedding_provider", "local")
        embedding_callable = kwargs.get("embedding_callable", None)

        if not callable(override_callable):
            raise ValueError("override_callable is required")
        if chunk_overlap_token_size >= chunk_token_size:
            raise ValueError("Overlap must be smaller than the chunk size")
        workspace = Path(working_dir)
        marker = workspace / "lightrag.workdir.marker"
        if workspace.is_symlink():
            raise ValueError("Choose a dedicated directory, not a symlink")
        workspace.mkdir(parents=True, exist_ok=True)
        if not marker.is_file():
            if any(workspace.iterdir()):
                raise ValueError("Choose an empty directory or an existing LightRAG workspace")
            marker.write_text("marker")

        # Create an async wrapper for the LiteLLM completion provider
        # LightRAG expects: async def func(prompt, system_prompt=None, history_messages=None, keyword_extraction=False, **kwargs)
        # LiteLLMCompletionProvider provides: def func(prompt)
        async def lightrag_compatible_wrapper(
            prompt: str,
            system_prompt: str = None,
            history_messages: list = None,
            keyword_extraction: bool = False,
            **kwargs
        ) -> str:
            import asyncio
            parts = [f"System: {system_prompt}"] if system_prompt else []
            parts.extend(f"{m['role']}: {m['content']}" for m in history_messages or []
                         if isinstance(m, dict) and "role" in m and "content" in m)
            parts.append(f"User: {prompt}")
            result = await asyncio.to_thread(override_callable, "\n\n".join(parts))
            if not isinstance(result, str) or not result.strip():
                raise ValueError("Completion provider returned no text")
            return result

        llm_func = lightrag_compatible_wrapper

        import asyncio
        if embedding_provider == "local":
            if not SENTENCE_TRANSFORMERS_AVAILABLE:
                raise ImportError("Install sentence-transformers for local embeddings")
            encoder = SentenceTransformer(embedding_model, trust_remote_code=False)
            async def encode(texts):
                return await asyncio.to_thread(encoder.encode, texts, convert_to_numpy=True)
        elif embedding_provider == "same_as_llm":
            if not callable(embedding_callable):
                raise ValueError("Connect a batch embedding callable returning numeric vectors")
            async def encode(texts):
                import inspect
                result = await asyncio.to_thread(embedding_callable, texts)
                return await result if inspect.isawaitable(result) else result
        elif embedding_provider in ("litellm", "openai"):
            import litellm
            async def encode(texts):
                result = await litellm.aembedding(model=embedding_model, input=texts)
                return [item["embedding"] for item in result.data]
        else:
            raise ValueError("Unsupported embedding provider")

        async def checked_embeddings(texts):
            values = np.asarray(await encode(texts), dtype=np.float32)
            if values.shape != (len(texts), embedding_dimension) or not np.isfinite(values).all():
                raise ValueError("Embedding shape or values do not match configuration")
            return values

        embedding_func = EmbeddingFunc(embedding_dim=embedding_dimension,
                                       max_token_size=8192, func=checked_embeddings)

        rag = LightRAG(
            working_dir=working_dir,
            chunk_token_size=chunk_token_size,
            chunk_overlap_token_size=chunk_overlap_token_size,
            llm_model_func=llm_func,
            llm_model_name=llm_model_name,
            enable_llm_cache=enable_llm_cache,
            embedding_func=embedding_func
        )
        if document:
            rag.insert(document)

        return (rag,)


class QueryNode(LightRAGBaseNode):
    @staticmethod
    def INPUT_TYPES():
        return {
            "required": {
                "rag": ("LIGHTRAG", {}),
                "query_text": ("STRING", {}),
                "mode": (["naive", "local", "global", "hybrid"], {"default": "naive"}),
            }
        }

    RETURN_TYPES = ("STRING",)
    FUNCTION = "query"

    def query(self, rag: LightRAG, query_text: str, mode: str):
        param = QueryParam(mode=mode)
        result = rag.query(query_text, param=param)

        return (result,)
