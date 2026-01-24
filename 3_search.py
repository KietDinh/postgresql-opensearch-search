from opensearchpy import OpenSearch
from sentence_transformers import SentenceTransformer
import os
import time

# --- CONFIG ---
OUTPUT_FILE = "search_results.txt"

# 1. Connect
client = OpenSearch(
    hosts=[{"host": "localhost", "port": 9200}],
    http_auth=None,
    use_ssl=False,
    verify_certs=False,
    ssl_show_warn=False,
)

model = SentenceTransformer("all-MiniLM-L6-v2")


def search_products(query_text, num_results=10):
    # 2. Vectorize User Query
    query_vector = model.encode(query_text).tolist()

    # 3. Search OpenSearch (With Timer)
    start_time = time.time()

    response = client.search(
        index="amazon-products",
        body={
            "size": num_results,
            "query": {
                "knn": {"vector_embedding": {"vector": query_vector, "k": num_results}}
            },
            "_source": ["unique_id", "desc", "price"],
        },
    )

    end_time = time.time()
    duration = end_time - start_time

    # Prepare Headers
    # We add the timing info right into the title line
    header_title = f"\n🔎 Query: '{query_text}' (Took {duration:.4f}s)"
    header_line = "-" * 90
    header_col = f"{'SCORE':<8} | {'PRICE':<8} | {'DESCRIPTION'}"

    # --- PRINT TO TERMINAL (Short Version) ---
    print(header_title)
    print(header_line)
    print(header_col)
    print(header_line)

    # --- WRITE TO FILE (Full Version) ---
    with open(OUTPUT_FILE, "a", encoding="utf-8") as f:
        f.write(header_title + "\n")
        f.write(header_line + "\n")
        f.write(header_col + "\n")
        f.write(header_line + "\n")

        hits = response["hits"]["hits"]
        if not hits:
            msg = "No results found."
            print(msg)
            f.write(msg + "\n")
            return

        for hit in hits:
            score = hit["_score"]
            src = hit["_source"]

            # Get data safely
            price = f"${src.get('price', 0.0):.2f}"
            full_description = src.get("desc", "No Description")

            # 1. Create Console Version (Truncated)
            console_desc = full_description
            if len(console_desc) > 65:
                console_desc = console_desc[:62] + "..."

            # 2. Print Rows
            print(f"{score:.4f}   | {price:<8} | {console_desc}")
            f.write(f"{score:.4f}   | {price:<8} | {full_description}\n")

        # Add a spacer in the file
        f.write("\n")


# --- TEST IT ---
if __name__ == "__main__":
    # Clear the file at the start
    if os.path.exists(OUTPUT_FILE):
        os.remove(OUTPUT_FILE)
        print(f"🗑️  Cleared old {OUTPUT_FILE}")

    # Run searches
    search_products("something for writing notes")
    search_products("toy for a toddler")
    search_products("kitchen appliance")

    print(f"\n✅ Full results saved to: {os.path.abspath(OUTPUT_FILE)}")
