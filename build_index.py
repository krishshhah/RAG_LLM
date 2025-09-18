import os
from pathlib import Path
import shutil

from dotenv import load_dotenv
load_dotenv()

from llama_index.core import (
    Settings,
    VectorStoreIndex,
    SummaryIndex,
    SimpleDirectoryReader,
    load_index_from_storage,
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.core.storage.storage_context import StorageContext

DATA_DIR = "./data"
PERSIST_DIR = "./storage"
REBUILD = True  # False = skip re-embedding if storage exists

# 0) Guardrails
d = Path(DATA_DIR)
if not d.exists() or not any(d.iterdir()):
    raise RuntimeError(f"No files found in {DATA_DIR}")

# 1) (Re)start clean if requested
if REBUILD and Path(PERSIST_DIR).exists():
    shutil.rmtree(PERSIST_DIR)

Path(PERSIST_DIR).mkdir(parents=True, exist_ok=True)

# 2) Configure chunking + embeddings
Settings.text_splitter = SentenceSplitter(chunk_size=512, chunk_overlap=64)
Settings.embed_model = HuggingFaceEmbedding(
    model_name="BAAI/bge-m3",
    normalize=True,
    embed_batch_size=8,   # drop to 4 if memory is tight on 8GB
)

if not REBUILD and any(Path(PERSIST_DIR).iterdir()):
    print(f"✅ Using existing indexes from {PERSIST_DIR}")
    storage = StorageContext.from_defaults(persist_dir=PERSIST_DIR)
    vector_index = load_index_from_storage(storage, index_id="vector")
    summary_index = load_index_from_storage(storage, index_id="summary")
else:
    # 3) Load docs
    docs = SimpleDirectoryReader(input_dir=DATA_DIR).load_data()

    # 4) Build fresh
    storage = StorageContext.from_defaults()
    vector_index = VectorStoreIndex.from_documents(
        docs, storage_context=storage, index_id="vector"
    )
    summary_index = SummaryIndex.from_documents(
        docs, storage_context=storage, index_id="summary"
    )

    # 5) Persist
    storage.persist(persist_dir=PERSIST_DIR)
    print(f"✅ Built and saved indexes to {PERSIST_DIR}")

print("Files:", [p.name for p in Path(PERSIST_DIR).glob("*.json")])
