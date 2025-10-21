# insert_data.py
from client import create_multimedia_collection
from sentence_transformers import SentenceTransformer
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import torch

# -----------------------------
# Embedding generators
# -----------------------------
def generate_text_embedding(texts, model_name='sentence-transformers/all-MiniLM-L6-v2'):
    model = SentenceTransformer(model_name)
    return model.encode(texts).tolist()

def generate_paragraph_embedding(paragraphs, model_name='all-MiniLM-L6-v2'):
    model = SentenceTransformer(model_name)
    return model.encode(paragraphs).tolist()

def generate_image_embedding(image_paths, model_name='openai/clip-vit-base-patch32'):
    images = [Image.open(p).convert("RGB") for p in image_paths]
    model = CLIPModel.from_pretrained(model_name)
    processor = CLIPProcessor.from_pretrained(model_name)
    inputs = processor(images=images, return_tensors="pt")
    with torch.no_grad():
        features = model.get_image_features(**inputs)
    return features.tolist()

# -----------------------------
# Insert function
# -----------------------------
def insert_data(collection, contents, embeddings, data_type):
    partition_map = {
        "text": "text_partition",
        "paragraph": "para_partition",
        "image": "image_partition"
    }
    partition_name = partition_map.get(data_type)
    if not partition_name:
        raise ValueError("Invalid data_type. Choose from 'text', 'paragraph', 'image'.")

    insert_list = [
        [i for i in range(len(contents))],  # id
        [data_type]*len(contents),          # type
        contents,                           # content
        embeddings                          # embedding
    ]
    collection.insert(insert_list, partition_name=partition_name)
    collection.flush()
    print(f"✅ Inserted {len(contents)} items into '{partition_name}'")

# -----------------------------
# Example usage
# -----------------------------
if __name__ == "__main__":
    collection = create_multimedia_collection()

    # Insert sample text
    texts = ["Milvus is a vector database", "Python is great for AI"]
    text_emb = generate_text_embedding(texts)
    insert_data(collection, texts, text_emb, data_type="text")

    # Insert sample paragraph
    paragraphs = ["Milvus is scalable and efficient for embedding search."]
    para_emb = generate_paragraph_embedding(paragraphs)
    insert_data(collection, paragraphs, para_emb, data_type="paragraph")

    # Insert sample images (replace paths with real images)
    images = ["image1.png", "image2.png"]
    img_emb = generate_image_embedding(images)
    insert_data(collection, images, img_emb, data_type="image")
