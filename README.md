# 三層記憶 Python 實驗

這是一個以 Python 實作、刻意保持簡單且可觀察的 AI Agent 記憶實驗，用來理解不同資訊如何被選擇並組合成 context。系統分成三層：

- `user.md`：每次都完整載入的 Built-in Memory
- `memories.json`：External Memory 的原始資料
- `memory.db`：由 JSON 建立、使用 BM25 排序的 SQLite FTS5 索引
- `memory_embeddings.npz`：由 JSON 建立的本機向量索引
- `knowledge/`：只有 routing 規則判定需要時才搜尋的 World Knowledge

執行時會印出 routing 決策、召回內容、相關分數、知識段落與最終 context。目前不會呼叫 LLM，也未直接整合 Hermes、Mnemosyne 或 Hindsight，讓 retrieval 問題不會被模型回答掩蓋，適合作為理解記憶分層與 context engineering 的起點。

## 安裝

需要 Python 3.10 以上與 [uv](https://docs.astral.sh/uv/)：

```bash
uv sync --python 3.11
```

專案使用 FastEmbed 在本機產生向量。第一次建立 embedding 索引時，會下載約 220 MB 的多語模型到 `.model-cache/`；記憶內容不會送往外部 embedding API。

## 執行

```bash
uv run python memory_agent.py "根據我的論文背景，用我偏好的語氣，向面試官解釋 Hybrid RAG。"
```

不帶問題時會進入互動輸入：

```bash
uv run python memory_agent.py
```

程式依序印出 routing、三層資料與最後組裝完成的 context。

## External Memory 搜尋

第一次執行時會自動建立 `memory.db`。修改 `memories.json` 後，請手動重建索引：

```bash
uv run python memory_agent.py --rebuild-memory-index
```

預設使用 SQLite FTS5：

```bash
uv run python memory_agent.py --memory-search fts5 "符合我偏好的面試回覆"
```

也可以切回第一版的 substring keyword matching，比較相同問題的召回順序：

```bash
uv run python memory_agent.py --memory-search keyword "符合我偏好的面試回覆"
```

FTS5 trace 會印出實際的 `MATCH query`。SQLite BM25 原始值越小代表越相關；程式將它取負值，因此畫面上的 relevance 分數越大越相關。

建立 embedding 索引：

```bash
uv run python memory_agent.py --rebuild-embedding-index
```

使用 cosine similarity 進行語意搜尋：

```bash
uv run python memory_agent.py --memory-search embedding "請幫我寫得像真人一點"
```

修改 `memories.json` 後，FTS5 與 embedding 索引都需要重建。目前預設策略仍是 `fts5`，必須明確指定 `--memory-search embedding` 才會載入模型。

### Hybrid Retrieval 與 relevance gate

Hybrid strategy 使用 Reciprocal Rank Fusion（RRF）合併 FTS5 與 embedding 名次，不直接相加不同量尺的 BM25 與 cosine 分數：

```text
RRF score = Σ weight / (60 + rank)
```

目前依小型 evaluation set 暫定：

```text
FTS5 weight = 1.1
Embedding weight = 1.0
Embedding minimum cosine = 0.25
```

FTS5 的直接文字證據獲得些微優先權；只有 cosine 達到門檻的純語意結果才會進入 context。執行：

```bash
uv run python memory_agent.py --memory-search hybrid "請幫我寫得像真人一點"
```

這些參數只適用目前模型、記憶與評估題目，資料改變後應重新校準。Relevance gate 也不能取代 source routing；天氣等即時問題仍應路由到對應 tool。

## 搜尋評估

`evaluation_cases.json` 包含直接關鍵字與語意改寫兩類問題。執行：

```bash
uv run python evaluate_search.py
```

報告會分別列出 keyword、FTS5 與 embedding 的召回順序，並計算：

- `Hit@3`：預期記憶是否出現在前三名。
- `MRR`：預期記憶越靠前分數越高；第一名為 1、第二名為 0.5，未召回為 0。

這份小型 evaluation set 不是正式 benchmark，而是調整搜尋策略時的固定比較基準。

## 四個建議問題

```text
請用我偏好的方式解釋什麼是資料管線。
幫我寫一段符合我之前偏好的面試回覆。
Hybrid RAG 有哪些常見設計？
根據我的論文背景，用我偏好的語氣，向面試官解釋 Hybrid RAG。
```

## 測試

```bash
uv run python -m unittest discover -s tests -v
```

## 刻意保留的限制

- 目前提供 substring keyword matching、SQLite FTS5 與本機 embedding 搜尋。
- keyword 分數是命中數，FTS5 分數來自 BM25；兩者都不是機率，也不能直接互相比較。
- embedding 分數是 cosine similarity。它可以找語意相近的文字，但一定會排出候選結果，目前尚未設定最低相關門檻。
- SQLite 預設的 `unicode61` tokenizer 不會替中文完整斷詞，因此 FTS5 索引仍使用 `memories.json` 中的人工 keywords。
- World Knowledge 的 chunking 只是依 Markdown 空白段落切分。
- 程式只建立 context，不負責呼叫 LLM。

下一階段可實作 hybrid retrieval，合併 FTS5 與 embedding 的排序，再使用相同問題比較召回結果。

## 參考來源

- [原始啟發影片（YouTube）](https://www.youtube.com/watch?v=R1TNGOZAOZs)
- [Hermes Agent](https://github.com/NousResearch/hermes-agent)
- [Mnemosyne](https://github.com/mnemosyne-oss/mnemosyne)
- [Hindsight](https://github.com/vectorize-io/hindsight)
- [Hindsight 論文](https://arxiv.org/abs/2512.12818)
- [SQLite FTS5 官方文件](https://www.sqlite.org/fts5.html)
- [FastEmbed](https://github.com/qdrant/fastembed)
