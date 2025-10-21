# client.py
from pymilvus import connections, FieldSchema, CollectionSchema, DataType, Collection
import certifi
import os

# Set SSL certificate path for gRPC
os.environ['GRPC_DEFAULT_SSL_ROOTS_FILE_PATH'] = certifi.where()

def connect_milvus(local=True, host="localhost", port="19530", uri=None, token=None):
    if local:
        connections.connect("default", host=host, port=port)
    else:
        connections.connect(
            "default", 
            uri=uri, 
            token=token, 
            secure=False
        )
    print("✅ Connected to Milvus")
    return "default"

def create_multimedia_collection(collection_name="multimedia_collection"):
    fields = [
        FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
        FieldSchema(name="type", dtype=DataType.VARCHAR, max_length=20),
        FieldSchema(name="content", dtype=DataType.VARCHAR, max_length=65535),
        FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=768)
    ]
    schema = CollectionSchema(fields, description="Multimodal collection for text, paragraph, image")

    if collection_name in Collection.list():
        collection = Collection(collection_name)
        print(f"Collection '{collection_name}' already exists")
    else:
        collection = Collection(name=collection_name, schema=schema)
        print(f"Collection '{collection_name}' created successfully")

    # Create partitions
    partitions = ["text_partition", "para_partition", "image_partition"]
    for p in partitions:
        if not collection.has_partition(p):
            collection.create_partition(p)
            print(f"Partition '{p}' created")
        else:
            print(f"Partition '{p}' already exists")

    return collection

# -----------------------------
# Example usage
# -----------------------------
if __name__ == "__main__":
    # Zilliz Cloud connection
    ZILLIZ_CLOUD_URI = "https://in03-553af7cc83f2c12.serverless.aws-eu-central-1.cloud.zilliz.com"
    ZILLIZ_CLOUD_TOKEN = "d6d038aa3316fbaa9863b2990d6b32b791a5ef559720d7dacfaf192fffd63f252ed4391c3db47003976c92222abcaf0f169f0160"
    
    # Connect to Zilliz Cloud
    connect_milvus(local=False, uri=ZILLIZ_CLOUD_URI, token=ZILLIZ_CLOUD_TOKEN)
    create_multimedia_collection()
