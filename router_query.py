from pathlib import Path
from typing import Tuple

from llama_index.core import (
    VectorStoreIndex,
    SummaryIndex,
    SimpleDirectoryReader,
    load_index_from_storage,
)
from llama_index.core.storage.storage_context import StorageContext
from llama_index.core.prompts import ChatPromptTemplate, ChatMessage, MessageRole
from llama_index.core.response_synthesizers import get_response_synthesizer
from llama_index.core.postprocessor import SimilarityPostprocessor
from llama_index.core.postprocessor import SentenceTransformerRerank


def is_short_query(query: str) -> bool:
    """Short/simple if <=10 words OR explicitly asks for a summary."""
    short_keywords = {"summary", "summarize", "brief", "short", "quick"}
    toks = query.lower().split()
    return any(t in short_keywords for t in toks)


def _build_synthesizers(system_prompt: str):
    """Create QA + Refine synthesizers that enforce tone/style (unchanged)."""
    sys_msg = ChatMessage(role=MessageRole.SYSTEM, content=system_prompt.strip())

    # Main QA template (retrieval answers)
    qa_tmpl = ChatPromptTemplate(
        message_templates=[
            sys_msg,
            ChatMessage(
                role=MessageRole.USER,
                content=(
                    "You must answer using ONLY the provided context.\n\n"
                    "Context:\n{context_str}\n\n"
                    "Question: {query_str}\n\n"
                    "Requirements:\n"
                    "- Be concise (5–8 sentences max).\n"
                    "- Keep the motivational, upbeat tone.\n"
                    "- Give 1–3 actionable tips when useful.\n"
                    "- Give responses in first person.\n"
                ),
            ),
        ]
    )

    # Refine template (when more context is added)
    refine_tmpl = ChatPromptTemplate(
        message_templates=[
            sys_msg,
            ChatMessage(
                role=MessageRole.USER,
                content=(
                    "Existing answer:\n{existing_answer}\n\n"
                    "Additional context:\n{context_msg}\n\n"
                    "Improve the answer ONLY if the new context adds value.\n"
                    "Preserve the motivational tone and concision."
                ),
            ),
        ]
    )

    qa_synth = get_response_synthesizer(
        text_qa_template=qa_tmpl,
        refine_template=refine_tmpl,
        response_mode="compact",  # tighter responses
    )
    return qa_synth


def _load_or_build_indices(
    data_dir: str,
    persist_dir: str,
    rebuild: bool,
) -> Tuple[SummaryIndex, VectorStoreIndex]:
    """
    Load Summary & Vector indexes from storage if present (and rebuild=False),
    otherwise build from docs and persist. Keeps index_ids: 'summary' and 'vector'.
    """
    pers_path = Path(persist_dir)
    have_storage = pers_path.exists() and any(pers_path.iterdir())

    if not rebuild and have_storage:
        storage = StorageContext.from_defaults(persist_dir=persist_dir)
        try:
            vector_index = load_index_from_storage(storage, index_id="vector")
            summary_index = load_index_from_storage(storage, index_id="summary")
            return summary_index, vector_index
        except Exception:
            # Storage exists but missing one of the indexes → fall through to rebuild
            pass

    # Build from docs and persist
    if not Path(data_dir).exists() or not any(Path(data_dir).iterdir()):
        raise RuntimeError(f"No files found in {data_dir}. Add docs before indexing.")

    documents = SimpleDirectoryReader(input_dir=data_dir).load_data()
    storage = StorageContext.from_defaults(persist_dir=persist_dir)

    vector_index = VectorStoreIndex.from_documents(
        documents, storage_context=storage, index_id="vector"
    )
    summary_index = SummaryIndex.from_documents(
        documents, storage_context=storage, index_id="summary"
    )

    storage.persist()
    return summary_index, vector_index


def RouterQueryEngine(
    data_dir: str = "./data",
    similarity_top_k: int = 4,
    system_prompt: str = (
        "You are a clear, upbeat, motivational coach. "
        "Be positive without fluff, practical, and encouraging. "
        "Use plain English, short energetic sentences, and offer concrete next steps. "
        "Make sure even if the statistics are not encouraging, you add a piece of motivational advice after."
    ),
    *,
    persist_dir: str = "./storage",
    rebuild: bool = True,  # set True only when you change ./data and want to re-index
):
    """
    Router with:
      - your prompt engineering (system + QA + refine templates),
      - both Summary & Vector engines (same routing behavior),
      - storage-backed load/build for fast startup.
    """
    # Build synthesizer (same tone/rules as before)
    qa_synth = _build_synthesizers(system_prompt)

    # Load or build indices (both)
    summary_index, vector_index = _load_or_build_indices(
        data_dir=data_dir, persist_dir=persist_dir, rebuild=rebuild
    )

    reranker = SentenceTransformerRerank(
        model="BAAI/bge-reranker-base",  # small, strong
        top_n=3
    )

    vector_engine = vector_index.as_query_engine(
        similarity_top_k=6,                 # retrieve a few extra
        response_synthesizer=qa_synth,
        node_postprocessors=[reranker],     # <-- rerank here
    )

    summary_engine = summary_index.as_query_engine(
        similarity_top_k=2,
        response_synthesizer=qa_synth,
    )

    # Router: summary only for explicit “summary/summarize/brief”, else vector
    def _route(q: str):
        toks = set(q.lower().split())
        return summary_engine if toks & {"summary", "summarize", "brief"} else vector_engine

    class _CustomRouter:
        def __init__(self, router_func):
            self._router = router_func

        def query(self, query: str):
            engine = self._router(query)
            return engine.query(query)

    return _CustomRouter(_route)