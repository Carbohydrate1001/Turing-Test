import os
import json
import numpy as np

RESULTS_DIR = "/mnt/data6t/ruiyu/jiabao/TuringTest/scripts/evaluate/results"


# 判断预测是否正确
def is_correct(pred_choice: str, audio_path: str) -> bool:
    true_pair = audio_path.split("/")[-3]  # e.g., .../zh/HH/zh_test_HH/... → HH
    if true_pair in ["MM", "HM"]:
        return pred_choice == "True"
    elif true_pair == "HH":
        return pred_choice == "False"
    else:
        return False


# 读取单个 JSON，返回逐样本 0/1
def process_json(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, dict) and "summary" in data:
        return []

    if isinstance(data, dict):
        data = [data]

    results = []
    for item in data:
        if "audio_file" not in item or "final_choice" not in item:
            continue
        audio_path = item["audio_file"]
        pred_choice = item["final_choice"]
        results.append(1 if is_correct(pred_choice, audio_path) else 0)
    return results


# 概率意义下的标准误差
def standard_error(values):
    n = len(values)
    if n == 0:
        return 0.0
    p = np.mean(values)
    return np.sqrt(p * (1 - p) / n)


def main():
    folder_stats = {}

    for subdir in sorted(os.listdir(RESULTS_DIR)):
        subpath = os.path.join(RESULTS_DIR, subdir)
        if not os.path.isdir(subpath):
            continue

        group_results = {"HH": [], "HM": [], "MM": [], "HH_HM": [], "ALL": []}

        for fname in os.listdir(subpath):
            if not fname.endswith(".json"):
                continue

            json_path = os.path.join(subpath, fname)
            results = process_json(json_path)
            if not results:
                continue

            # 文件名格式: results_{lang}_{pair}.json
            parts = fname.replace(".json", "").split("_")
            pair = parts[2]

            if pair == "HH":
                group_results["HH"].extend(results)
                group_results["HH_HM"].extend(results)
            elif pair == "HM":
                group_results["HM"].extend(results)
                group_results["HH_HM"].extend(results)
            elif pair == "MM":
                group_results["MM"].extend(results)

            group_results["ALL"].extend(results)

        # 每个子文件夹统计
        folder_stats[subdir] = {
            g: {
                "mean": np.mean(r) if r else 0.0,
                "stderr": standard_error(r),
                "n": len(r),
            }
            for g, r in group_results.items()
        }

    # 打印
    print("==== 每个文件夹统计 ====")
    for folder, stats in folder_stats.items():
        print(f"\nFolder: {folder}")
        for g, vals in stats.items():
            print(
                f"  {g}: Mean={vals['mean']:.4f}, SE={vals['stderr']:.4f}, N={vals['n']}"
            )


if __name__ == "__main__":
    main()
