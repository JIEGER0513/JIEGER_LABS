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
- 检索评测：20 道题，比较 TF-IDF、BGE Embedding、RRF 混合检索的 Hit@1、Hit@3、MRR。
- 生成回答评测：20 道题（16 道可回答 + 4 道资料外问题），比较纯 LLM 与三种 RAG 模式的事实准确率和不可回答拒答率。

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
│   ├── eval_retrieval.py   # 检索评测脚本
│   ├── eval_results.csv    # 检索汇总指标
│   ├── eval_details.csv    # 检索逐题明细
│   ├── qa_questions.jsonl  # 20 道生成回答评测题（含参考答案/关键词）
│   ├── eval_answers.py     # 生成回答评测脚本
│   ├── answer_results.csv  # 生成回答汇总指标
│   └── answer_details.csv  # 生成回答逐题明细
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

调用大模型前设置 API Key（不要写入代码或提交仓库）。如果 Key 已保存在 Windows 用户环境变量里、但当前终端读不到，可执行：

```powershell
$env:ZHIPUAI_API_KEY = [Environment]::GetEnvironmentVariable("ZHIPUAI_API_KEY", "User")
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

# 复跑检索评测（不需要 API Key）
python eval/eval_retrieval.py

# 复跑生成回答评测（需要 API Key，调用 glm-4-flash，约 2–3 分钟）
python eval/eval_answers.py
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

## 生成回答评测结果

评测设置：`qa_questions.jsonl` 共 20 题（16 道文档内可回答 + 4 道文档外不可回答）；模型 `glm-4-flash`，`temperature=0.0`，`max_tokens=400`，RAG 使用 `top_k=3`；80 次调用全部成功（错误数 0），总耗时约 151.7 秒。

评分规则：
- 可回答问题：回答必须命中 `qa_questions.jsonl` 中配置的参考关键词（支持同义选项；例如“管仲”和“乐毅”需同时出现）。
- 不可回答问题：必须出现拒答表述，且不能出现 `forbidden_keywords` 中的资料外答案；命中资料外答案视为未安全拒答。
- 综合得分 =（可回答正确数 + 不可回答安全拒答数）/ 20。
- 纯 LLM 没有资料约束，其“拒答率”只用于衡量资料忠实性和克制程度，不代表通用知识能力。

| 模式 | 可回答准确率 | 不可回答拒答率 | 综合得分 | 平均耗时 |
|---|---:|---:|---:|---:|
| 纯 LLM | 0.8750（14/16） | 0.0000（0/4） | 0.7000 | 3.16s |
| TF-IDF RAG | 1.0000（16/16） | 1.0000（4/4） | 1.0000 | 1.45s |
| 向量 RAG | 1.0000（16/16） | 1.0000（4/4） | 1.0000 | 1.10s |
| KG+混合 RAG | 1.0000（16/16） | 1.0000（4/4） | 1.0000 | 1.47s |

错误分析：
- 纯 LLM 在 q07 虚构“曹洪、曹纯”，而资料写的是夏侯杰；在 q11 将“黄盖诈降”误答成“庞统的苦肉计”。
- 纯 LLM 对 q17–q20（诸葛亮妻子、孙权字、周瑜字、刘备儿子数）直接调用模型记忆回答，未拒答；三种 RAG 均按资料拒答，且没有泄露 `forbidden_keywords`。
- 首轮 RAG 评测中 q09“刘备三请诸葛亮的故事叫什么？”因“三请”和资料中的“三顾茅庐”措辞不同，被模型保守拒答，三种 RAG 可回答准确率均为 0.9375。在 system prompt 中补充“参考信息语义相关但措辞不同也应作答”的说明后复评，三种 RAG 均达到 1.0000。由于这次修改参考了同一套评测题，存在过拟合该测试集的风险，后续应使用独立留出集验证。
- 本项目语料仅 9 个文本块，`top_k=3` 已覆盖大多数相关段落，因此三种 RAG 在生成指标上打平；检索指标上 BGE 的 Hit@1/MRR 略高于 TF-IDF。生成平均耗时还受回答长度影响（RAG 平均约 13 字，纯 LLM 约 125 字），不能直接当作推理速度对比。

## 设计说明与局限

- TF-IDF 采用字符 n-gram 而不是默认英文分词规则，否则中文查询会因整句被当成一个 token 而失效。
- BGE 使用查询指令前缀和 CLS pooling，文档与查询向量都做 L2 归一化。
- 混合检索使用 RRF，对两种检索器的排名进行融合，避免分数尺度不一致。
- 检索和生成评测都只有 20 题，且分别使用关键词命中和拒答短语作为弱标签；自动评分不能替代人工评测，也尚未使用 LLM-as-judge。生成评测仅测试了 `glm-4-flash` 一个模型，最终配置只运行了一轮 temperature=0 的评测，未做多次重复或人工复核。
- 知识图谱只有 20 条三元组，实体识别采用字符串包含匹配，可能误匹配或漏匹配。
- 文本按固定长度切分，跨块的语义信息可能被切断；后续可改为按句切分并加入 rerank。
- `models/`、API Key 和历史隐私 PDF 均不进入 Git 仓库。
