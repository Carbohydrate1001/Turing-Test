import json
import os
import yaml
import numpy as np

parameter_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../utils/parameters.yaml")

with open(parameter_path, "r") as f:
    parameters = yaml.safe_load(f)
    
base_path = parameters["base_path"]
seed = parameters["seed"]

JSON_DIRECTORY = os.path.join(base_path, f"Data/json")
TEST_AUDIO_DIRECTORY = os.path.join(base_path, "Data/audio/test")
TRAIN_AUDIO_DIRECTORY = os.path.join(base_path, "Data/audio/train")
JSON_OUTPUT_DIR = os.path.join(JSON_DIRECTORY, f"{seed}")
CONCEPT_OUTPUT_DIR = os.path.join(base_path, f"Data/concept_scores/{seed}")
os.makedirs(JSON_OUTPUT_DIR, exist_ok=True)
os.makedirs(CONCEPT_OUTPUT_DIR, exist_ok=True)


def detect_language(filename: str) -> str:
    basename = os.path.basename(filename)
    if basename.startswith(("en", "dailytalk", "Ses")):
        return "en"
    return "cn"


def extract_concept_scores_from_entry(conversations):
    scores_list = []
    for item in conversations:
        if item.get("from") == "gpt":
            try:
                gpt_value = json.loads(item["value"])
            except (json.JSONDecodeError, TypeError):
                continue
            if not isinstance(gpt_value, dict):
                continue
            if "evidence" not in gpt_value:
                continue
            evidence = gpt_value["evidence"]
            scores = []
            for v in evidence.values():
                if isinstance(v, (int, float)):
                    scores.append(v - 1)
                else:
                    raise ValueError(f"Missing score value: {v}")
            scores_list.append(np.array(scores, dtype=np.float32))
    return scores_list


def process_train_file(input_path: str, jsonl_output: str, concept_output: str):
    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        data = [data]

    results = []
    all_scores = []

    for item in data:
        audio_name = item.get("audios", [None])[0]
        
        if audio_name is None or audio_name == "":
            continue
        
        if os.path.isabs(audio_name):
            audio_path = audio_name
        else:
            audio_path = os.path.join(TRAIN_AUDIO_DIRECTORY, audio_name)

        gpt_conv = next((c for c in item["conversations"] if c["from"] == "gpt"), None)
        if gpt_conv is None:
            continue

        try:
            gpt_value = json.loads(gpt_conv["value"])
        except (json.JSONDecodeError, TypeError):
            continue
        final_result = gpt_value.get("final_result", None)
        if final_result is None:
            continue

        if str(final_result).lower() == "true":
            label = 1
            label_text = "machine"
        else:
            label = 0
            label_text = "human"

        results.append({
            "audio": audio_path,
            "label": label,
            "label_text": label_text,
            "language": detect_language(audio_name)
        })

        scores_list = extract_concept_scores_from_entry(item["conversations"])
        all_scores.extend(scores_list)

    with open(jsonl_output, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    if all_scores:
        all_scores = np.stack(all_scores, axis=0)
        np.save(concept_output, all_scores)
        print(f"[Train fine-grained scores saved] {concept_output}, shape={all_scores.shape}")

    print(f"[Train preprocessing completed] {len(results)} samples saved to {jsonl_output}")
    return data, results, all_scores


def process_test_file(input_path: str, jsonl_output: str, audio_dir: str):
    with open(input_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    results = []

    for item in data:
        audio_path = os.path.join(audio_dir, item['name'])

        if item['type'] == 'HM':
            label = 1
            label_text = "machine"
        elif item['type'] == 'HH':
            label = 0
            label_text = "human"
        elif item['type'] == 'MM':
            label = 1
            label_text = "tts"
        else:
            continue

        results.append({
            "audio": audio_path,
            "label": label,
            "label_text": label_text,
            "language": detect_language(item['name'])
        })

    with open(jsonl_output, 'w', encoding='utf-8') as out_f:
        for r in results:
            out_f.write(json.dumps(r, ensure_ascii=False) + '\n')

    print(f"[Test preprocessing completed] {len(results)} samples saved to {jsonl_output}")


def split_and_save(json_path, jsonl_path, scores, output_dir, seed=39):
    with open(jsonl_path, "r", encoding="utf-8") as f:
        data1 = [json.loads(line) for line in f]

    with open(json_path, "r", encoding="utf-8") as f:
        data2 = json.load(f)

    assert len(data1) == len(data2), "The number of samples in JSON and JSONL is inconsistent"
    n = len(data1)

    np.random.seed(seed)
    indices = np.arange(n)
    np.random.shuffle(indices)

    train_end = int(0.8 * n)
    train_idx = indices[:train_end]
    val_idx = indices[train_end:]

    splits = {
        "train": (train_idx, "train_split.jsonl", "train_split.json", "train_concept_scores.npy"),
        "val": (val_idx, "validation_split.jsonl", "validation_split.json", "validation_concept_scores.npy"),
    }

    for split, (idx, jsonl_file, json_file, npy_file) in splits.items():
        with open(os.path.join(output_dir, jsonl_file), "w", encoding="utf-8") as f:
            for i in idx:
                f.write(json.dumps(data1[i], ensure_ascii=False) + "\n")

        with open(os.path.join(output_dir, json_file), "w", encoding="utf-8") as f:
            json.dump([data2[i] for i in idx], f, ensure_ascii=False, indent=2)

        if len(scores) > 0:
            subset_scores = [scores[i] for i in idx if i < len(scores)]
            if subset_scores:
                subset_scores = np.stack(subset_scores, axis=0)
                np.save(os.path.join(CONCEPT_OUTPUT_DIR, npy_file), subset_scores)
                print(f"[{split} concept scores saved] {npy_file}, shape={subset_scores.shape}")

    print(f"[Split completed] train={len(train_idx)}, val={len(val_idx)}")


def main():
    os.makedirs(CONCEPT_OUTPUT_DIR, exist_ok=True)

    train_input = os.path.join(JSON_DIRECTORY, "meta/train_dataset.json")
    train_output_jsonl = os.path.join(JSON_OUTPUT_DIR, "train_dataset.jsonl")
    train_output_scores = os.path.join(CONCEPT_OUTPUT_DIR, "train_concept_scores.npy")

    data, results, scores = process_train_file(train_input, train_output_jsonl, train_output_scores)

    split_and_save(train_input, train_output_jsonl, scores, JSON_OUTPUT_DIR, seed)

    test_input = os.path.join(JSON_DIRECTORY, "meta/test_dataset.json")
    test_output_jsonl = os.path.join(JSON_OUTPUT_DIR, "test_dataset.jsonl")

    process_test_file(test_input, test_output_jsonl, TEST_AUDIO_DIRECTORY)


if __name__ == "__main__":
    main()
