# 使用步骤

## 1. 数据集预处理

输入：dataset.json \
格式：
```json
    {
        "conversations": [
            {
                "from": "system",
                "value": "System_prompt"
            },
            {
                "from": "human",
                "value": "User_prompt"
            },
            {
                "from": "gpt",
                "value": "Concept scores, Classification label"
            }
        ],
        "audios": [
            "Path of corresponding audio file"
        ]
    }
```
执行以下命令，将完整数据集拆分为 **train : val = 8 : 2**：

``` bash
python dataset_preprocess --input TuringTest/models/CB-LLMs/qwenCBLLM/json/dataset_complete.json --output_dir TuringTest/models/CB-LLMs/qwenCBLLM/json
```

输出结果目录：\
`TuringTest/models/CB-LLMs/qwenCBLLM/json`

------------------------------------------------------------------------

## 2. 获取概念分数

运行以下命令，生成各个数据集的 **归一化概念分数文件**（`.npy`）：

``` bash
python get_concept_scores.py --input_dir TuringTest/models/CB-LLMs/qwenCBLLM/json --output_dir TuringTest/models/CB-LLMs/qwenCBLLM/concept_scores
```

输出结果目录：\
`TuringTest/models/CB-LLMs/qwenCBLLM/concept_scores`\
其中包含 train / val / test 的概念分数文件。

------------------------------------------------------------------------

## 3. 训练 CBL 层

运行以下命令开始训练 **CBL 层**（仅调优 CBL 层参数）：

``` bash
python train_CBL.py --tune_cbl_only
```

------------------------------------------------------------------------


