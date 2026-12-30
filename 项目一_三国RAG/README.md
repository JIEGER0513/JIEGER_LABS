# 项目一：三国人物智能问答系统（RAG）

基于《三国演义》人物资料的检索增强生成（RAG）项目：知识图谱 + TF-IDF + BGE 中文语义向量 + RRF 混合检索 + 智谱 GLM 生成回答。原来的课程 Notebook `nlp_lab2.ipynb` 保留作为实验记录，工程入口为 `rag_app.py`。

## 功能

- 知识图谱：读取 `data/group1/kg.csv`，支持实体查询和问题实体识别。
- 文档检索：将 `data/group1/docs.txt` 切分为 `150` 字、重叠 `20` 字的文本块。
- 三种检索方式：
  - `tfidf`：字符 1–2 gram TF-IDF + FAISS 内积检索。
  - `embedding`：`BAAI/bge-small-zh-v1.5`（CLS pooling、归一化）+ FAISS。
  - `hybrid`：TF-IDF 与 Embedding 的 Reciprocal Rank Fusion（RRF，k=60）。
- RAG 生成：按需拼接知识图谱上下文和检索片段，调用智谱 GLM 回答；没有 API Key 时仍可运行检索与评测。
- Gradio 演示界面。
- 20 题检索评测，输出 Hit@1、Hit@3、MRR。

## 目录

```text
项目一_三国RAG/
├── nlp_lab2.ipynb          # 原始课程实验 Notebook
├── rag_app.py              # 模块化 RAG 入口
├── data/group1/
│   ├── kg.csv              # 知识图谱三元组（GBK）
│   └── docs.txt            # 三国人物文档
├── eval/
│   ├── questions.jsonl     # 20 道检索评测题
│   ├── eval_retrieval.py   # 评测脚本
│   ├── eval_results.csv    # 汇总指标
│   └── eval_details.csv    # 逐题明细
├── models/                 # 本地模型，不提交 Git
├── comparison.csv          # 原 Notebook 三方案回答对比
├── kg.html                 # 知识图谱可视化
└── requirements.txt
```

## 环境与模型

优先使用项目已配置的虚拟环境解释器：

```powershell
C:\Users\JIEGER\PyCharmMiscProject\.venv\Scripts\python.exe
```

安装依赖：

```powershell
pip install -r requirements.txt
```

Embedding 模型下载（约 92 MB，放在 `models/bge-small-zh-v1.5`，该目录已被 `.gitignore` 忽略）：

```powershell
$env:HF_ENDPOINT = "https://hf-mirror.com"
python -c "from huggingface_hub import snapshot_download; snapshot_download('BAAI/bge-small-zh-v1.5', local_dir='models/bge-small-zh-v1.5')"
```

调用大模型前设置 API Key（不要写入代码或提交仓库）：

```powershell
$env:ZHIPUAI_API_KEY = "你的新 Key"
```

## 运行

在项目一目录执行：

```powershell
# 只检索，不调用大模型
python rag_app.py --query "关羽的武器是什么？" --method hybrid --retrieve-only

# 完整 RAG 回答（需要 API Key）
python rag_app.py --query "关羽的武器是什么？" --method hybrid

# 禁用向量检索，仅用 TF-IDF
python rag_app.py --query "关羽的武器是什么？" --method tfidf --retrieve-only --no-embedding

# 启动 Gradio
python rag_app.py --demo

# 重新生成知识图谱网页
python rag_app.py --export-kg

# 复跑检索评测
python eval/eval_retrieval.py
```

索引构建在每次启动时完成；当前语料只有 9 个文本块，Embedding 计算约 0.1–0.2 秒。

## 检索评测结果

评测集：20 道题，9 个文档块，18 个知识图谱实体；按 `evidence` 关键词命中文档块计算 Hit@1、Hit@3 和 MRR。

| 方法 | Hit@1 | Hit@3 | MRR |
|---|---:|---:|---:|
| TF-IDF（字符 1–2 gram） | 0.8500 | 1.0000 | 0.9250 |
| BGE-small-zh-v1.5 | 0.9000 | 1.0000 | 0.9500 |
| Hybrid（RRF） | 0.9000 | 1.0000 | 0.9500 |

可以看到，在这个小型语料上 TF-IDF 已经很强，BGE 的提升主要体现在 Hit@1 和 MRR；混合检索与 BGE 持平。

## 设计说明与局限

- TF-IDF 采用字符 n-gram 而不是默认英文分词规则，否则中文查询会因整句被当成一个 token 而失效。
- BGE 使用查询指令前缀和 CLS pooling，文档与查询向量都做 L2 归一化。
- 混合检索使用 RRF，对两种检索器的排名进行融合，避免分数尺度不一致。
- 评测集只有 20 题，且用关键词命中作为弱标签，指标只能说明检索行为，不能完全代表回答质量；LLM 回答尚未做自动答案评测。
- 知识图谱只有 20 条三元组，实体识别采用字符串包含匹配，可能误匹配或漏匹配。
- 文本按固定长度切分，跨块的语义信息可能被切断；后续可改为按句切分并加入 rerank。
- `models/`、API Key 和历史隐私 PDF 均不进入 Git 仓库。
