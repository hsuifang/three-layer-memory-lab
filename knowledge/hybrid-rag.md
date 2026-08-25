# Hybrid RAG

Hybrid RAG 結合兩種以上的檢索方法，例如關鍵字檢索、向量檢索、SQL 查詢或 Knowledge Graph。它會針對不同類型的問題選擇合適的檢索方式，改善單一方法的限制。

常見架構會先判斷問題類型，再路由到全文搜尋、向量資料庫或結構化資料庫。系統也可以合併多路結果，經過 reranking 後選出最後要放進 context 的內容。

設計時需要觀察 retrieval precision、recall、延遲、成本與最終回答品質。不是接上的檢索來源越多越好；無關內容也可能讓回答品質下降。
