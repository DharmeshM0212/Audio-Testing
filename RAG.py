import json
from qdrant_client import QdrantClient
from qdrant_client.http import models
from sentence_transformers import SentenceTransformer


COLLECTION_NAME = "unit_inferences"

client = QdrantClient(
    url="https://92c72aae-c629-40af-97b3-7d2caa967b46.us-west-1-0.aws.cloud.qdrant.io:6333", 
    api_key="eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIn0.qJM5b2Sh5x-g1F0YCM-kvy7IIA7tohoeFUDRZpCZQIk",
)

client.recreate_collection(
    collection_name=COLLECTION_NAME,
    vectors_config=models.VectorParams(size=384, distance=models.Distance.COSINE)
)

embedder = SentenceTransformer('all-MiniLM-L6-v2')

def json_to_search_text(data: dict) -> str:
    """Convert JSON inference to a searchable text string."""
    pred = data["model"]["pred_label"]
    pmax = data["model"]["p_max"]
    severities = json.dumps(data["severities"], indent=2)
    return f"Prediction: {pred}, confidence: {pmax}, severities: {severities}"

def ingest_inference(json_path):
    # Load JSON
    with open(json_path, "r") as f:
        data = json.load(f)

    # Create embedding from searchable text
    search_text = json_to_search_text(data)
    embedding = embedder.encode(search_text).tolist()

    # Metadata for filtering
    metadata = {
        "unit_id": data["unit_id"],
        "timestamp": data["timestamp"],
        "pred_label": data["model"]["pred_label"],
        "p_max": data["model"]["p_max"],
        "guardrail_decision": data["guardrails"]["decision"]
    }

    # Store in Qdrant with payload
    client.upsert(
        collection_name=COLLECTION_NAME,
        points=[
            models.PointStruct(
                id=int(data["unit_id"].split("_")[1]),  # unique numeric ID
                vector=embedding,
                payload={
                    "metadata": metadata,
                    "full_json": data  
                }
            )
        ]
    )

if __name__ == "__main__":
    ingest_inference("C:/Users/DHARMESH M/Documents/Projects/HEAD-TEST/out/qc_result_step4.json")