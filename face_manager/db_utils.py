import chromadb
import os

# --- CHROMADB CONFIG ---
DB_PATH = "./db"
COLLECTION_NAME = "faceoff_production"

def get_collection():
    """Returns the ChromaDB collection instance."""
    client = chromadb.PersistentClient(path=DB_PATH)
    # We explicitly use cosine similarity for face embeddings
    return client.get_or_create_collection(
        name=COLLECTION_NAME, 
        metadata={"hnsw:space": "cosine"}
    )

def add_to_chroma(person_id, embedding, name):
    """Stores a face embedding linked to a Django Person ID."""
    collection = get_collection()
    collection.upsert(
        embeddings=[embedding],
        documents=[name],
        ids=[str(person_id)]
    )

def query_chroma(embedding, n_results=1):
    """Queries the database for the closest face match."""
    collection = get_collection()
    return collection.query(
        query_embeddings=[embedding],
        n_results=n_results
    )

def delete_from_chroma(person_id):
    """Removes a face from the vector database."""
    collection = get_collection()
    collection.delete(ids=[str(person_id)])
