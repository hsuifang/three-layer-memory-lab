# 三層記憶 Python 實驗

這是一個以 Python 實作、刻意保持簡單且可觀察的 AI Agent 記憶實驗，用來理解不同資訊如何被選擇並組合成 context。系統分成三層：

- `user.md`：每次都完整載入的 Built-in Memory
- `memories.json`：依問題中的關鍵字計分，取回最相關三筆 External Memory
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

- 搜尋是可預測的 substring keyword matching，不是語意搜尋。
- 分數只是命中的關鍵字數量，不能視為機率。
- World Knowledge 的 chunking 只是依 Markdown 空白段落切分。
- 程式只建立 context，不負責呼叫 LLM。

下一階段適合一次只換掉一個零件，例如先把 External Memory 改為 SQLite FTS5，再比較相同問題的搜尋結果。

## 參考來源

- [原始啟發影片（YouTube）](https://www.youtube.com/watch?v=R1TNGOZAOZs)
- [Hermes Agent](https://github.com/NousResearch/hermes-agent)
- [Mnemosyne](https://github.com/mnemosyne-oss/mnemosyne)
- [Hindsight](https://github.com/vectorize-io/hindsight)
- [Hindsight 論文](https://arxiv.org/abs/2512.12818)
