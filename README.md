# AI_Labs

三个项目的统一目录，文件夹编号与简历、《项目详解》保持一致（项目一=三国 RAG，项目二=情感分析，项目三=群智能算法）。PyCharm 直接打开本目录即可（已将 `C:\Users\JIEGER\AI_Labs` 配置为项目根目录）。

> 课程实验编号对照：课程实验一 = 情感分析（项目二），课程实验二 = 三国 RAG（项目一），课程实验三 = 群智能算法（项目三）。Notebook 文件名保留了课程里的 `nlp_lab1` / `nlp_lab2`。

## 目录结构

- `项目一_三国RAG/`
  - `rag_app.py`：工程化入口，支持 KG、TF-IDF、BGE Embedding、RRF 混合检索、RAG 回答和 Gradio
  - `eval/`：20 题检索评测与 20 题生成回答评测脚本、题目和结果（Hit@1/Hit@3/MRR、准确率/拒答率）
  - `nlp_lab2.ipynb`（课程实验二）：知识图谱 + TF-IDF/FAISS + 智谱 LLM 的原始 RAG Notebook
  - `data/group1/`：`kg.csv`、`docs.txt`（三国组）
  - `models/bge-small-zh-v1.5/`：本地 BGE 模型（不提交 Git）
  - `comparison.csv`、`kg.html`：运行输出
- `项目二_情感分析/`
  - `nlp_lab1.ipynb`（课程实验一）：BERT 情感分析 Notebook
  - `data/`：`full_train.csv`、`val.csv`、`test.csv`
  - `models/hfl_rbt3/`：预训练模型
  - `my_sentiment_model/`：微调后保存的模型
- `项目三_群智能算法/`
  - `problem1_blocking_flowshop.py`：阻塞流水车间 GA
  - `problem2_vrptw_aco.py`：VRPTW 改进 ACO
  - 两张对应结果图

## 运行环境

使用已有的虚拟环境解释器：

```powershell
C:\Users\JIEGER\PyCharmMiscProject\.venv\Scripts\python.exe
```

统一安装依赖（Jupyter 支持与三个项目的依赖均已包含）：

```powershell
& "C:\Users\JIEGER\PyCharmMiscProject\.venv\Scripts\python.exe" -m pip install -r requirements.txt
```

项目一（三国RAG）的检索、评测和 `--retrieve-only` 无需 API Key；完整 RAG 回答和 Gradio 演示需设置智谱 API Key 环境变量（不要写进代码或提交到仓库）。Embedding 使用本地 `models/bge-small-zh-v1.5` 模型：

```powershell
$env:ZHIPUAI_API_KEY = "你的新 Key"
```

## 运行方式

- 项目一（三国RAG）：在 `项目一_三国RAG` 目录下运行：

```powershell
& "C:\Users\JIEGER\PyCharmMiscProject\.venv\Scripts\python.exe" rag_app.py --query "关羽的武器是什么？" --method hybrid --retrieve-only
& "C:\Users\JIEGER\PyCharmMiscProject\.venv\Scripts\python.exe" eval\eval_retrieval.py
& "C:\Users\JIEGER\PyCharmMiscProject\.venv\Scripts\python.exe" eval\eval_answers.py
```

  `eval_answers.py` 会调用 `glm-4-flash` 约 80 次，耗时约 2–3 分钟，需要可用 API Key；结果与错误分析见 `项目一_三国RAG/README.md`。

  也可用 PyCharm 打开 `项目一_三国RAG/nlp_lab2.ipynb` 查看原始课程实验过程。
- 项目二（情感分析）：打开 `项目二_情感分析/nlp_lab1.ipynb` 运行。
- 项目三（群智能算法）：在 `项目三_群智能算法` 目录下运行：

```powershell
& "C:\Users\JIEGER\PyCharmMiscProject\.venv\Scripts\python.exe" problem1_blocking_flowshop.py
& "C:\Users\JIEGER\PyCharmMiscProject\.venv\Scripts\python.exe" problem2_vrptw_aco.py
```

## 注意

- 原 `项目一_三国RAG/data/group1/` 中含姓名和学号的 PDF 报告已删除；公开仓库前再检查文档和 Notebook 是否残留个人信息。
- 旧目录 `C:\Users\JIEGER\nlp_lap` 与 `C:\Users\JIEGER\swarm_intelligence_lab` 已迁移到本目录，旧 `.idea` 配置不再使用。
