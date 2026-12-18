
from llama_index.core import SimpleDirectoryReader
from llama_index.core.node_parser import SentenceSplitter

# STEP 1: Load documents
documents = SimpleDirectoryReader(
    input_dir="./data"
).load_data()

print("Number of documents loaded:", len(documents))

# STEP 2: Configure the chunking strategy
splitter = SentenceSplitter(
    chunk_size=200,
    chunk_overlap=40
)

# STEP 3: Split documents into smaller nodes
nodes = splitter.get_nodes_from_documents(documents)

print("Total chunks generated:", len(nodes))




from llama_index.core import Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

# Configure the embedding model
Settings.embed_model = HuggingFaceEmbedding(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

print("Embedding model loaded successfully!")


import chromadb

# Create a persistent ChromaDB client
chroma_client = chromadb.PersistentClient(
    path="./storage/chroma_db"
)

print("Connected to ChromaDB successfully!")


# Name of our collection
collection_name = "blaze_company_documents"

# Reset only this demo collection for a clean experiment
existing = [
    c.name for c in chroma_client.list_collections()
]

if collection_name in existing:
    chroma_client.delete_collection(collection_name)

# Create a fresh collection
chroma_collection = chroma_client.create_collection(
    name=collection_name
)

print("Collection created successfully!")


from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.core import StorageContext

# Connect the ChromaDB collection to LlamaIndex
vector_store = ChromaVectorStore(
    chroma_collection=chroma_collection
)

# Configure the storage backend
storage_context = StorageContext.from_defaults(
    vector_store=vector_store
)

print("LlamaIndex connected to ChromaDB!")



from llama_index.core import VectorStoreIndex

# Create an index using the already-created chunks
index = VectorStoreIndex(
    nodes,
    storage_context=storage_context,
    show_progress=True
)

print("Embeddings generated and stored successfully!")




# Check the number of records stored
print("Total records in ChromaDB:", chroma_collection.count())

# Retrieve one stored record
stored_data = chroma_collection.get(
    limit=1,
    include=["documents", "metadatas", "embeddings"]
)

print("\nStored document:")
print(stored_data["documents"][0])

print("\nStored metadata:")
print(stored_data["metadatas"][0])

print("\nEmbedding dimensions:")
print(len(stored_data["embeddings"][0]))

print("\nFirst 10 embedding values:")
print(stored_data["embeddings"][0][:10])




# Create a retriever
retriever = index.as_retriever(
    similarity_top_k=3
)

# Search for relevant chunks
results = retriever.retrieve(
    "What are the company's working hours?"
)

print("\nRetrieved results:\n")

for i, result in enumerate(results):
    print(f"Result {i + 1}")
    print("Similarity score:", result.score)
    print("Content:", result.get_content())
    print("-" * 50)



