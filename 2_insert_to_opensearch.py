import psycopg2
import time
from opensearchpy import OpenSearch, helpers
from sentence_transformers import SentenceTransformer

# --- CONFIGURATION ---
BATCH_SIZE = 500  # Process 500 items at a time (Sweet spot for CPU)

# 1. Connect to Postgres
pg_conn = psycopg2.connect(
    dbname="10k_Amazon_Products",
    user="nextproject",
    password="nextproject",
    host="localhost",
)

# 2. Connect to OpenSearch
client = OpenSearch(
    hosts=[{"host": "localhost", "port": 9200}],
    http_auth=None,
    use_ssl=False,
    verify_certs=False,
    ssl_show_warn=False,
    timeout=60,  # Increase timeout for large batches
)

# 3. Load Model
print("Loading AI Model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

# 4. Prepare Index
index_name = "amazon-products"
index_body = {
    "settings": {
        "index.knn": True,
        "number_of_shards": 2,  # Better for 10M records
        "refresh_interval": "-1",  # IMPORTANT: Pauses indexing refresh for speed
    },
    "mappings": {
        "properties": {
            "unique_id": {"type": "keyword"},
            "desc": {"type": "text"},
            "price": {"type": "float"},
            "vector_embedding": {
                "type": "knn_vector",
                "dimension": 384,
                "method": {
                    "name": "hnsw",
                    "engine": "faiss",
                    "space_type": "innerproduct",
                    "parameters": {"ef_construction": 128, "m": 16},
                },
            },
        }
    },
}

# Purge & Recreate
if client.indices.exists(index=index_name):
    client.indices.delete(index=index_name)
    print(f"🗑️  Purged old index: {index_name}")

client.indices.create(index=index_name, body=index_body)
print(f"✅ Created new index: {index_name}")


# --- THE BATCH GENERATOR ---
def process_data():
    # Create a "Server Side Cursor" (named cursor)
    # This keeps the 10M rows on the server, not in your RAM.
    with pg_conn.cursor(name="stream_cursor") as cursor:
        cursor.itersize = 2000  # Prefetch 2000 rows

        print("Executing SQL query...")
        cursor.execute('SELECT unique_id, "desc", price FROM products')

        total_processed = 0

        while True:
            # 1. Fetch a chunk
            rows = cursor.fetchmany(BATCH_SIZE)
            if not rows:
                break  # Done!

            # 2. Prepare text batch for AI (Much faster than loops)
            texts_to_encode = []
            clean_rows = []

            for row in rows:
                uid, description, price = row

                # Handle Nulls
                if not description:
                    description = ""
                if not price:
                    price = 0.0

                texts_to_encode.append(description)
                clean_rows.append((uid, description, price))

            # 3. Batch Vectorize (The Speedup)
            embeddings = model.encode(texts_to_encode)

            # 4. Yield Actions for OpenSearch
            for i, (uid, desc, price) in enumerate(clean_rows):
                yield {
                    "_index": index_name,
                    "_id": str(uid),
                    "_source": {
                        "unique_id": str(uid),
                        "desc": desc,
                        "price": float(price),
                        "vector_embedding": embeddings[i].tolist(),
                    },
                }

            total_processed += len(rows)
            if total_processed % 30000 == 0:
                print(f"Processed {total_processed} records...")


# --- RUN IT ---
print("🚀 Starting Stream...")
start_time = time.time()

# parallel_bulk is slightly faster than helpers.bulk for massive data
# thread_count=4 uses 4 CPU threads to upload
for success, info in helpers.parallel_bulk(
    client, process_data(), thread_count=4, chunk_size=BATCH_SIZE
):
    if not success:
        print("Error:", info)

# Reset refresh interval to default so you can search
client.indices.put_settings(index=index_name, body={"index.refresh_interval": "1s"})

end_time = time.time()
print(f"🎉 DONE! 10M records indexed in {(end_time - start_time)/60:.2f} minutes.")
