# search_test.py
from client import create_multimedia_collection
from insert_data import generate_text_embedding, generate_paragraph_embedding, generate_image_embedding

def search_data(collection, query_embedding, data_type, top_k=5):
    partition_map = {
        "text": "text_partition",
        "paragraph": "para_partition",
        "image": "image_partition"
    }
    partition_name = partition_map.get(data_type)
    results = collection.search(
        data=[query_embedding],
        anns_field="embedding",
        param={"metric_type": "IP", "params": {"nprobe": 10}},
        limit=top_k,
        partition_names=[partition_name]
    )
    print(f"🔍 Search results in '{partition_name}':")
    for hits in results:
        for hit in hits:
            print(f"id={hit.id}, score={hit.score}, content={hit.entity.get('content')}")

# -----------------------------
# Example usage
# -----------------------------
if __name__ == "__main__":
    collection = create_multimedia_collection()

    # Search text
    query_text = generate_text_embedding(["AI development using Python"])[0]
    search_data(collection, query_text, data_type="text")

    # Search paragraph
    query_para = generate_paragraph_embedding(["Vector databases for AI"])[0]
    search_data(collection, query_para, data_type="paragraph")

    # Search image (replace with your own image path)
    query_img = generate_image_embedding(["image1.png"])[0]
    search_data(collection, query_img, data_type="image")
