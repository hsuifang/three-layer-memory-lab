# 三層記憶 Python 實驗

這是一個以 Python 實作、刻意保持簡單且可觀察的 AI Agent 記憶實驗，用來理解不同資訊如何被選擇並組合成 context。系統分成三層：

- `user.md`：每次都完整載入的 Built-in Memory
- `memories.json`：External Memory 的原始資料
- `memory.db`：由 JSON 建立、使用 BM25 排序的 SQLite FTS5 索引
- `knowledge/`：只有 routing 規則判定需要時才搜尋的 World Knowledge

執行時會印出 routing 決策、召回內容、相關分數、知識段落與最終 context。目前不會呼叫 LLM，也未直接整合 Hermes、Mnemosyne 或 Hindsight，讓 retrieval 問題不會被模型回答掩蓋，適合作為理解記憶分層與 context engineering 的起點。

## 執行

需要 Python 3.10 以上，不需安裝套件：

```bash
python3 memory_agent.py "根據我的論文背景，用我偏好的語氣，向面試官解釋 Hybrid RAG。"
```

不帶問題時會進入互動輸入：

```bash
python3 memory_agent.py
```

程式依序印出 routing、三層資料與最後組裝完成的 context。

## External Memory 搜尋

第一次執行時會自動建立 `memory.db`。修改 `memories.json` 後，請手動重建索引：

```bash
python3 memory_agent.py --rebuild-memory-index
```

預設使用 SQLite FTS5：

```bash
python3 memory_agent.py --memory-search fts5 "符合我偏好的面試回覆"
```

也可以切回第一版的 substring keyword matching，比較相同問題的召回順序：

```bash
python3 memory_agent.py --memory-search keyword "符合我偏好的面試回覆"
```

FTS5 trace 會印出實際的 `MATCH query`。SQLite BM25 原始值越小代表越相關；程式將它取負值，因此畫面上的 relevance 分數越大越相關。

## 搜尋評估

`evaluation_cases.json` 包含直接關鍵字與語意改寫兩類問題。執行：

```bash
python3 evaluate_search.py
```

報告會分別列出兩種策略的召回順序，並計算：

- `Hit@3`：預期記憶是否出現在前三名。
- `MRR`：預期記憶越靠前分數越高；第一名為 1、第二名為 0.5，未召回為 0。

這份小型 evaluation set 不是正式 benchmark，而是後續導入中文斷詞或 embedding 時的固定比較基準。

## 四個建議問題

```text
請用我偏好的方式解釋什麼是資料管線。
幫我寫一段符合我之前偏好的面試回覆。
Hybrid RAG 有哪些常見設計？
根據我的論文背景，用我偏好的語氣，向面試官解釋 Hybrid RAG。
```

## 測試

```bash
python3 -m unittest discover -s tests -v
```

## 刻意保留的限制

- 目前提供 substring keyword matching 與 SQLite FTS5，兩者都不是語意搜尋。
- keyword 分數是命中數，FTS5 分數來自 BM25；兩者都不是機率，也不能直接互相比較。
- SQLite 預設的 `unicode61` tokenizer 不會替中文完整斷詞，因此 FTS5 索引仍使用 `memories.json` 中的人工 keywords。
- World Knowledge 的 chunking 只是依 Markdown 空白段落切分。
- 程式只建立 context，不負責呼叫 LLM。

下一階段可加入中文斷詞器或 embedding 搜尋，再使用相同問題比較召回結果。

## 參考來源

- [原始啟發影片（YouTube）](https://www.youtube.com/watch?v=R1TNGOZAOZs)
- [Hermes Agent](https://github.com/NousResearch/hermes-agent)
- [Mnemosyne](https://github.com/mnemosyne-oss/mnemosyne)
- [Hindsight](https://github.com/vectorize-io/hindsight)
- [Hindsight 論文](https://arxiv.org/abs/2512.12818)
- [SQLite FTS5 官方文件](https://www.sqlite.org/fts5.html)
