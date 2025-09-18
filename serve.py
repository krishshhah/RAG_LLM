# serve.py

# ---- silence noisy INFO logs ----
import logging
logging.basicConfig(level=logging.WARNING)          # root at WARNING
logging.disable(logging.INFO)                       # nuke all INFO and below globally

# (optional) belt & suspenders: quiet specific libraries
for name in [
    "httpx", "httpcore", "openai", "llama_index",
    "llama_index_instrumentation", "urllib3", "aiohttp.access",
]:
    logging.getLogger(name).setLevel(logging.WARNING)
    logging.getLogger(name).propagate = False
# ---------------------------------

import os, sys, time
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from llama_index.core import Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama
from router_query import RouterQueryEngine

# serve.py (build_engine)
def build_engine():
    # Caches & embeddings
    Settings.embed_model = HuggingFaceEmbedding("BAAI/bge-m3", normalize=True)

    # Faster LLM + smaller outputs
    Settings.llm = Ollama(
        model="qwen2.5:3b-instruct",   # try "phi3:mini" for max speed
        request_timeout=120,            # shorter timeout (because faster model)
        temperature=0.1,
        top_p=0.9,
        max_tokens=1024,               # shorter outputs
    )

    prompt = (
        "You are a clear, upbeat coach. Be practical, concise, and encouraging. "
        "Use plain English, short sentences, and give concrete next steps."
    )

    qe = RouterQueryEngine(
        data_dir="./data",
        persist_dir="./storage",
        similarity_top_k=2,  # global default
        system_prompt=prompt,
        rebuild=True,
    )
    return qe

def main():
    print("Booting router…")
    t0 = time.perf_counter()
    qe = build_engine()
    print(f"Ready in {time.perf_counter()-t0:.2f}s. Type 'exit' to quit.")
    print("Tip: start your question with the word 'summary' to force the summary route.\n")

    while True:
        try:
            q = input("Q: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            return
        if not q or q.lower() in {"exit", "quit"}:
            print("Bye!")
            return

        t1 = time.perf_counter()
        resp = qe.query(q)
        dt = time.perf_counter() - t1
        print("\nA:", str(resp))
        print(f"\n(time: {dt:.2f}s)\n")

if __name__ == "__main__":
    print("Python exe:", sys.executable)
    main()