import dora
import os
# import pyarrow as pa


def main():
    node = dora.Node()
    dataset_path = os.getenv("DATASET_PATH")
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset path not found: {dataset_path}")

    for event in node:
        if event["type"] == "INPUT":
            dora_id = event["id"]
            dora_data = event["value"]
            print(f"dora_id: {dora_id}, dora_data: {dora_data}")


if __name__ == "__main__":
    main()
