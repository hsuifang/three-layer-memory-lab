# 三層記憶 Python 實驗

這是一個以 Python 實作、刻意保持簡單且可觀察的 AI Agent 記憶實驗，用來理解不同資訊如何被選擇並組合成 context。系統分成三層：

- `user.md`：每次都完整載入的 Built-in Memory
- `memories.json`：External Memory 的原始資料
- `memory.db`：由 JSON 建立、使用 BM25 排序的 SQLite FTS5 索引
- `memory_embeddings.npz`：由 JSON 建立的本機向量索引
- `knowledge/`：只有 routing 規則判定需要時才搜尋的 World Knowledge

執行時會印出 routing 決策、召回內容、相關分數、知識段落與最終 context。除了單獨觀察 retrieval，也能選擇呼叫 OpenAI Responses API，比較沒有記憶與加入三層 context 後的回答。專案尚未直接整合 Hermes、Mnemosyne 或 Hindsight，適合作為理解記憶分層與 context engineering 的起點。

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

## 呼叫 LLM 與 A/B 比較

複製環境設定範例並在本機填入 API key；`.env` 已由 Git 排除：

```bash
cp .env.example .env
```

```dotenv
OPENAI_API_KEY=your_api_key
OPENAI_MODEL=gpt-5.6-sol
```

只使用完整三層 context 呼叫一次 OpenAI Responses API：

```bash
uv run python memory_agent.py --memory-search hybrid --call-llm \
  "根據我的論文背景，用我偏好的語氣，向面試官解釋 Hybrid RAG。"
```

執行有／無記憶 A/B 比較會呼叫 API 兩次：

```bash
uv run python memory_agent.py --memory-search hybrid --compare-context \
  "根據我的論文背景，用我偏好的語氣，向面試官解釋 Hybrid RAG。"
```

兩次請求使用相同 model、instructions 與問題，差別只有是否加入三層 context。程式會印出兩個回答與各自的 token usage。API 請求設定 `store=False`，但仍會將本次 context 傳送至 OpenAI 並產生 API 用量。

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
- embedding 分數是 cosine similarity。它可以找語意相近的文字，但相關門檻 `0.25` 只依目前的小型資料集校準，不能直接套用到其他資料。
- SQLite 預設的 `unicode61` tokenizer 不會替中文完整斷詞，因此 FTS5 索引仍使用 `memories.json` 中的人工 keywords。
- World Knowledge 的 chunking 只是依 Markdown 空白段落切分。
- rule-based routing 仍依賴人工維護的關鍵字，尚未處理所有問題類型。
- Hybrid Retrieval 可能召回語意相近但對當前回答幫助有限的記憶，仍需要更好的篩選或 reranking。

## 實驗 Memo：留給下一階段的問題

這個最小實驗已驗證：Agent 的重要工作，是從固定偏好、相關過往記憶與領域知識中，組合出適合目前問題的 context。A/B 測試也顯示，沒有記憶時，LLM 只能提供通用的 Hybrid RAG 說明；加入三層 context 後，回答才會準確連結 ifang 的財務問答論文、NL2SQL、向量檢索與表達偏好。

同時也留下了一個值得追查的現象：檢索結果中出現「偏好先用小型實驗理解新技術」，雖然語意上與 ifang 有關，卻不是回答論文問題所必需的內容。這表示「成功召回」不等於「值得放進 context」，也是下一階段要處理的核心問題。

明天再做四件事：

1. **降低召回雜訊**：觀察無關記憶為何進入前三名，嘗試調整門檻、top-k 或加入 reranking。
2. **逐層消融測試**：分別移除 Built-in、External 與 World Knowledge，比較每一層對答案的實際影響。
3. **設計 Memory 寫入流程**：定義什麼內容值得長期保存，以及新增、更新、去重與刪除的規則。
4. **比較正式 Memory Provider**：完成基本流程後，再評估 Mnemosyne 或 Hindsight 如何接手 recall、關聯與 reflection。

另外，LLM 本身原本就知道 Hybrid RAG，因此目前的測試無法完全隔離 World Knowledge 的貢獻。後續可以加入模型不可能預先知道的虛構規格或專案內部知識，做更嚴格的 knowledge retrieval 測試。

## 參考來源

- [原始啟發影片（YouTube）](https://www.youtube.com/watch?v=R1TNGOZAOZs)
- [Hermes Agent](https://github.com/NousResearch/hermes-agent)
- [Mnemosyne](https://github.com/mnemosyne-oss/mnemosyne)
- [Hindsight](https://github.com/vectorize-io/hindsight)
- [Hindsight 論文](https://arxiv.org/abs/2512.12818)
- [SQLite FTS5 官方文件](https://www.sqlite.org/fts5.html)
- [FastEmbed](https://github.com/qdrant/fastembed)
- [OpenAI API quickstart](https://developers.openai.com/api/docs/quickstart)
- [OpenAI Responses API](https://developers.openai.com/api/reference/resources/responses)
