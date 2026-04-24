import chromadb
import os

DB_PATH = "./db"
COLLECTION_NAME = "office_peeps_v2"

try:
    if not os.path.exists(DB_PATH):
        print(f"ERROR: DB path {DB_PATH} does not exist.")
    else:
        client = chromadb.PersistentClient(path=DB_PATH)
        collections = client.list_collections()
        print(f"Collections: {[c.name for c in collections]}")
        
        if COLLECTION_NAME in [c.name for c in collections]:
            collection = client.get_collection(name=COLLECTION_NAME)
            print(f"Collection {COLLECTION_NAME} exists.")
            print(f"Count: {collection.count()}")
            if collection.count() > 0:
                print("First item peek:")
                print(collection.peek(1))
        else:
            print(f"ERROR: Collection {COLLECTION_NAME} NOT FOUND.")
except Exception as e:
    print(f"CRITICAL ERROR: {e}")
