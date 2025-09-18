import json
import numpy as np
import os

INPUT_DIRECTORY = "/mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/Data/json"
OUTPUT_DIRECTORY = "/mnt/data6t/ruiyu/jiabao/TuringTest/models/CB-LLMs/qwenCBLLM/Data/concept_scores"

def extract_concept_scores(input_json, output_dir):
    base_name = os.path.basename(input_json).replace("_dataset.json", "_concept_scores.npy")
    save_path = os.path.join(output_dir, base_name)

    with open(input_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    all_scores = []

    for entry in data:
        if "conversations" not in entry:
            continue
        for item in entry["conversations"]:
            if item["from"] == "gpt":
                try:
                    gpt_value = json.loads(item["value"])
                except (json.JSONDecodeError, TypeError):
                    gpt_value = item["value"]

                if "evidence" not in gpt_value:
                    continue

                evidence = gpt_value["evidence"]
                scores = list(evidence.values())
                # Scores range from 0 to 4, functioning as index
                scores = np.array(scores, dtype=np.float32) - 1

                all_scores.append(scores)

    if len(all_scores) == 0:
        print(f"[Warning] No scores are found in {input_json} ")
        return

    all_scores = np.stack(all_scores, axis=0)
    np.save(save_path, all_scores)

    print(f"[Complete] Saving to {save_path}, shape={all_scores.shape}")


if __name__ == "__main__":
    os.makedirs(OUTPUT_DIRECTORY, exist_ok=True)

    target_files = [
        "train_dataset.json",
        "val_dataset.json",
    ]

    for fname in target_files:
        input_path = os.path.join(INPUT_DIRECTORY, fname)
        if not os.path.exists(input_path):
            print(f"[Skip] Path not found: {input_path}")
            continue
        extract_concept_scores(input_path, OUTPUT_DIRECTORY)
