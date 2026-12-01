# Báo cáo Lab Day 17 — Agent Knowledge Base

**Họ tên:** Mai Huy Hoạt · **MSSV:** 2A202603656 · **Provider / model:** `LLM_PROVIDER=openai`, `MODEL_STRONG=gpt-5.6-terra`, `MODEL_FAST=gpt-5.6-luna`

## 0. Đọc repo (mục 0.1)

1. **Công bằng:** mọi hệ thống gọi cùng một `llm.chat()` (cùng provider, model, `max_tokens`, system prompt của generator), chỉ *context* thay đổi; benchmark đo riêng từng câu bằng `llm.reset_usage()`. Token của các thread song song được cộng vào counter của **caller** trong `llm.imap()`: mỗi worker reset usage riêng, xong thì `_merge(parent, child)` dưới lock — nhờ vậy chi phí index/benchmark không bị mất.
2. **Metadata** (`kb.crawl.read_page`): `url, title, section, prev, next, links, symbols, markdown`. `prev/next` → cạnh `NEXT` (Part 5a); `links` → `LINKS_TO` + tool `follow_links` (Part 3) + `RELATED` gián tiếp; `symbols` → node `Symbol` + cạnh `MENTIONS`/`MEMBER_OF` và là tín hiệu seed cho GraphRAG (Part 6a).
3. **Loại câu:** single_hop 13, multi_hop 4, cross_component 3, aggregation 2, unanswerable 2, conflict 1. Dự đoán trước khi chạy: flat sẽ thua ở **multi_hop, cross_component, conflict** (thông tin rải nhiều trang) và có thể thua ở **aggregation** (cần liệt kê đủ nhiều trang).

## 1. Khám phá corpus

| Section | Số trang | | Section | Số trang |
|---|---|---|---|---|
| timeline-js | 24 | | basics | 8 |
| timeline-react | 21 | | best-practices | 7 |
| examples | 13 | | integrations | 6 |
| features | 12 | | about | 5 |
| installing | 10 | | graph-nexus / site | 3 / 1 |

Trang dài nhất `graph-nexus-timeline-js-api` (41.246 ký tự) / ngắn nhất `examples-teammessages` (105 ký tự) · **16 cặp gần trùng** (Jaccard shingle-5 ≥ 0,5, đều là `timeline-js-* ↔ timeline-react-*`, cao nhất 0,98) · Top symbol: `Chart.load` (12 trang), `Chart.layout` (10), `Chart.foreground` (8); 34/110 trang có symbol, 434 lượt mention.

**Nhận xét:** (i) 45/110 trang là Timeline JS/React gần như sao chép → chunk-level retrieval dễ trả hai bản trùng làm nhiễu context và làm wiki phình; (ii) thông tin cần cho multi_hop/cross_component nằm rải ở các section khác nhau (ví dụ q11 cần `features`, `about`, `integrations`), nên top-6 theo BM25 dễ hụt một phía; (iii) một số chỗ **mâu thuẫn thật** (PDF export) nằm ở hai section cách xa nhau.

## 2. Chunking, BM25, flat RAG

`heading_chunks`: 809 chunk (median 386 ký tự) vs `fixed_chunks`: 499 chunk (mỗi chunk 1.200 ký tự).

| Câu | Gold page(s) | `fixed` top-6 | `heading` top-6 |
|---|---|---|---|
| q01 | graph-nexus-integrations-webgl | 1/1 | 1/1 |
| q09 | basics-map-mode + basics-combos | 1/2 | 1/2 |
| q11 | pdf-export + about-security + third-party-libraries | **2/3** | **3/3** |
| q13 | timeline-js-migration | 1/1 | 1/1 |
| q18 | about-deprecation-process + installing-upgrading | 1/2 | 1/2 |
| q20 | installing-upgrading | 1/1 | 1/1 |
| q23 | about-performance + basics-combos + layout-basics | 3/3 | 3/3 |

Recall@6 trung bình trên 23 câu có gold: **fixed 0,920 vs heading 0,935**; số câu đủ recall: 19/23 vs 20/23. Khác biệt duy nhất là q11: `fixed` cắt giữa trang nên mất đoạn "Dependencies" của `pdf-export`, còn `heading` giữ nguyên section đó.

**Vì sao breadcrumb + tokenizer giúp BM25:** breadcrumb (`PDF Export > Dependencies`) lặp lại từ khoá chủ đề trong *mọi* chunk của section, tăng `tf` cho truy vấn kiểu "PDF export … dependency" và làm chunk đứng riêng vẫn đủ ngữ cảnh. `tokenize()` tách `GraphNexus.webGLSupport()` thành `graphnexus.webglsupport`, `webglsupport`, `web`, `gl`, `support` — nhờ đó câu hỏi tự nhiên ("check WebGL support") khớp đúng API symbol mà không cần embedding.

## 3. Agentic loop

| Câu | Số bước | Chuỗi hành động | Dừng vì |
|---|---|---|---|
| q01 (dừng ngay) | 1 | `answer()` | judge thấy đủ sau search đầu (sufficient=True) |
| q13 (cần search thêm) | 2 | `search("Nexus Timeline 2.0 closed groups replace")[+2] → answer()` | đủ sau 1 vòng |
| q24 (unanswerable) | 3 | `search(license cost)[+1] → search(pricing per dev)[+1] → search(...)[+0]` | **kẹt**: hành động không thêm evidence mới, sufficient=False → generator từ chối trả lời |
| q07 (aggregation) | 4 | 4 lần `search` (+4, +1, +2, +1), hết budget | hết `max_steps`, sufficient=False |

Trên 25 câu: 14 lượt `search` + 21 lượt `answer`; trung bình **1,40 bước, 2,40 lời gọi** (max 4 bước / 5 gọi). Flat chỉ 1,0 lời gọi → agentic tốn **~2,4× số lời gọi** và 2.119 vs 999 token vào (+112%), bù lại accuracy 96% vs 90%.

*Lưu ý trung thực:* không câu nào trong 25 câu chọn `follow_links`/`open_page`; judge ưu tiên `search` vì snippet BM25 thường đủ. Đây là hạn chế của controller chứ không phải của tool — muốn thấy `follow_links` phải hạ `k` của `tool_search` xuống 1–2.

## 4. Compiled wiki

Wiki tìm ra **12 dòng CONFLICT**, trong đó có đúng mâu thuẫn PDF (trích nguyên văn `data/wiki/_lint.md`):

> **export**: CONFLICT: PDF export needs no dependency because the PDF writer is built into Nexus. [graph-nexus-features-pdf-export] vs PDF export uses PDFKit and can also use SVG-to-PDFKit. [graph-nexus-integrations-third-party-libraries]

Kiểm tra trên trang gốc: `graph-nexus-features-pdf-export` viết "None. The PDF writer is built into Nexus"; `graph-nexus-about-security` dòng 27 viết "Using PDF chart export requires importing PDFKit and optionally SVG-to-PDFKit". Mâu thuẫn là **thật**, không phải model bịa. Nhờ đó `wiki` là hệ thống duy nhất đạt 1,0 ở q11.

Chi phí index wiki (`out/index_costs.json`): **22 lời gọi strong**, 71.744 token vào / 33.000 ra, 305 s, **$0,5395** (notes 110 trang dùng fast tier nằm trong `out/page_notes.json`, 991 facts, 16 trang bị gộp do trùng).

## 5. Knowledge graph

| Lớp | Node | Cạnh | Chi tiết |
|---|---|---|---|
| (a) deterministic | 399 (Page 110, Symbol 266, Object 12, Section 11) | 1.420 | IN_SECTION 110, NEXT 95, LINKS_TO 347, MENTIONS 434, MEMBER_OF 434 |
| (b) llm | thêm 634 entity | 717 triple | CONFIGURED_BY 228, REQUIRES 153, PART_OF 147, DEFAULT_IS 98, ALTERNATIVE_TO 32, INCOMPATIBLE_WITH 29, IGNORES 18, REPLACED_BY 12 |
| (c) derived | — | 1.540 | MENTIONED_IN 1.022, RELATED 518 |
| **tổng** | **1.033** | **3.677** | 110 lời gọi strong, 117.093 in / 82.918 out, **$1,2292** |

- **Tỉ lệ triple bị loại (đo trên đúng 110 prompt đã cache):** 731 triple được model đề xuất, 717 giữ lại → **1,9% sai ontology** (14 triple dùng quan hệ ngoài 8 quan hệ cho phép), **0,0% sai evidence**. Evidence check gần như không bắt được gì vì model trích đúng nguyên văn; rủi ro thật là *quan hệ* bịa chứ không phải *trích dẫn* bịa.
- **3 triple hữu ích nhất:** `3D view -[INCOMPATIBLE_WITH]-> map mode` (q10, đúng 100% ở mọi retrieval system); `closed groups -[REPLACED_BY]-> lens` (q13/q14); `EigenCentrality -[IGNORES]-> link direction` (q07).
- **1 triple sai lọt lưới:** `Transfer volumes -[CONFIGURED_BY]-> Transfer volumes` [examples-centrality], evidence "## Transfer volumes Off On". Lọt vì `evidence_ok()` chỉ kiểm tra *chuỗi con* (≥8 ký tự) — tiêu đề section là chuỗi con hợp lệ của trang, và ontology không cấm head = tail. Ngoài ra các triple đảo nghĩa (`A -[CONFIGURED_BY]-> B` và `B -[CONFIGURED_BY]-> A`, 4 cặp) cũng lọt vì không có kiểm tra đối xứng.

## 6. GraphRAG

- **q11:** subgraph chứa `page:graph-nexus-features-pdf-export`, `page:graph-nexus-about-security`, `page:graph-nexus-installing-upgrading`, các trang cài đặt (plain-js/rollup/webpack) — **thiếu `graph-nexus-integrations-third-party-libraries`**. Flat top-6 có đủ 3/3 trang gold và lấy được câu "PDF export requires PDFKit" → flat trả lời đúng một phía, graph cũng vậy (0,5). Điểm khác: fact `PDF export -[REQUIRES]-> PDFKit` **nằm trong context của graph** nhưng bị xếp sau 40 fact khác, generator chọn phía "requires" mà không nêu mâu thuẫn.
- **Bỏ hub cut-off:** subgraph 221→336 node, 534→941 cạnh, nhưng context vẫn bị cắt ở `MAX_FACTS=40` nên **độ dài context không đổi (9.091 ký tự) và recall giữ nguyên 0,67** — hub cut-off tiết kiệm thời gian BFS chứ không cải thiện chất lượng trong cấu hình này. 5 hub lớn nhất: `page:graph-nexus-api-signatures` (202), `obj:Chart` (171), `page:graph-nexus-api` (127).
- Recall trang của graph chỉ **0,73** vs flat 0,935 vì `textualize` xếp hạng trang theo *số fact được giữ*, không theo BM25 của câu hỏi; trang gold thường ở trong subgraph nhưng không vào top-6 (q19: gold `installing-upgrading` có trong subgraph, recall vẫn 0).

## 7. Benchmark

| system | accuracy | gold-page recall | latency (s) | LLM calls | tokens in / out | cost / q (USD) | errors |
|---|---|---|---|---|---|---|---|
| closed_book | 42% | 0% | 4,94 | 1,0 | 51 / 313 | 0,0039 | 0 |
| flat | 90% | 93% | 1,94 | 1,0 | 999 / 57 | 0,0027 | 0 |
| **agentic** | **96%** | 92% | 4,42 | 2,4 | 2.119 / 147 | 0,0026 | 0 |
| wiki | 86% | **98%** | 1,99 | 1,0 | 1.888 / 68 | 0,0046 | 0 |
| graph | 68% | 73% | 1,93 | 1,0 | 2.141 / 49 | 0,0049 | 0 |
| hybrid | 90% | 96% | 1,87 | 1,0 | 2.323 / 55 | 0,0053 | 0 |

**1. Thắng theo loại câu:** agentic thắng multi_hop (100% vs 88%), aggregation (100% vs 75%) và cross_component (100%); wiki thắng conflict (100% vs 50%) và có recall cao nhất (98%). Dẫn chứng: **q07** — flat 0,5 (chỉ nêu betweenness), agentic 1,0 (nêu đủ PageRank/betweenness nhận direction và EigenCentrality bỏ qua); **q11** — chỉ wiki 1,0 vì nó đọc trang chủ đề đã biên dịch sẵn dòng CONFLICT, còn flat/graph/hybrid đều trả lời "Yes, requires PDFKit" (0,5). Dự đoán ở mục 0 đúng một nửa: flat **không** thua cross_component (100%) nhưng thua rõ ở multi_hop và conflict.

**2. Recall có giải thích được accuracy?** Phần lớn có (tương quan dương: wiki 98%→86%, graph 73%→68%), nhưng có ngoại lệ ngược: **q15** wiki recall 1,0 mà score 0,0 (trang `features-3d-view` có trong context nhưng câu trả lời là "The documentation does not cover this" — lỗi generation, không phải retrieval); **q19** graph recall 1,0 mà score 0,0 (cùng kiểu); **q14** graph recall 0,0 → 0,0. Vậy recall là điều kiện cần, không đủ: 2/25 câu có recall cao vẫn sai vì generator bỏ qua context.

**3. Điểm hoà vốn:** flat $0,00268/câu, wiki $0,00459, graph $0,00487, agentic $0,00260.
- wiki: tiết kiệm **−$0,00191/câu** (wiki *đắt hơn* vì context dài) → **không bao giờ hoà vốn** với index $0,5395.
- graph: **−$0,00219/câu** → **không bao giờ hoà vốn** với index $1,2292.
- agentic: tiết kiệm +$0,00008/câu, index 0 → hoà vốn ngay, nhưng mức tiết kiệm nằm trong nhiễu.
Kết luận: trên corpus 110 trang, chi phí index lớn hơn phần tiết kiệm token rất nhiều; wiki/graph chỉ đáng khi tài liệu lớn hơn hàng chục lần hoặc khi context phải ngắn (latency/limit token).

**4. Kiểm tra tay 5 câu** (tự chấm theo `JUDGE_SYSTEM`, so với judge): agentic/q07 judge 1,0 — tôi 1,0 ✔; hybrid/q18 judge 0,5 — tôi 0,5 ✔ (thiếu "major versions ~once a year"); wiki/q15 judge 0,0 — tôi 0,0 ✔ (từ chối trả lời sai); graph/q19 judge 0,0 — tôi 0,0 ✔; flat/q04 judge 1,0 — tôi 1,0 ✔. **Đồng ý 5/5.** Thiên lệch có thể có: judge cùng model với generator (`gpt-5.6-terra`) nên dễ ưu tiên câu trả lời giống văn phong của chính nó và ưu tiên câu dài/nhiều bullet (Zheng 2023; Panickssery 2024). Ví dụ nghi vấn: agentic/q07 được 1,0 dù đưa thêm chi tiết `degree/closeness direction:'any'` không có trong reference — judge cho qua vì "không mâu thuẫn", đúng luật nhưng có thể dễ dãi.

**5. Ý nghĩa thống kê (bootstrap 1.000 lần, 25 câu có hoàn lại, so với flat):**

| so sánh | Δ accuracy | 95% CI | Kết luận |
|---|---|---|---|
| agentic − flat | +0,060 | [0,000, +0,120] | chưa đủ bằng chứng (CI chạm 0) |
| wiki − flat | −0,040 | [−0,160, +0,060] | không khác biệt |
| hybrid − flat | 0,000 | [−0,060, +0,060] | không khác biệt |
| graph − flat | −0,220 | [−0,380, −0,060] | **graph kém hơn có ý nghĩa** |
| agentic − graph | +0,280 | [+0,120, +0,460] | **agentic hơn có ý nghĩa** |

Với 25 câu, **chênh lệch ≥ ~12 điểm % mới có ý nghĩa**; chênh 4–6 điểm như wiki/hybrid vs flat là nhiễu. Vì vậy không thể nói "agentic tốt hơn flat" ở mức 96% vs 90% — chỉ nói agentic tốt hơn **graph**.

**Giới hạn:** 25 câu, chạy 1 lần, judge cùng model với generator, giá token lấy từ `.env` (2/12 và 0,2/1,2 USD per 1M — theo bảng giá tôi khai, không phải hoá đơn); kết quả benchmark có cache nên latency là latency gốc được replay.

## 8. Khuyến nghị

Với một bộ tài liệu SDK thật của công ty, tôi sẽ chọn **agentic retrieval (BM25 + judge đủ ngữ cảnh)** làm mặc định: nó thắng ở multi_hop/aggregation, không có chi phí index, và chỉ tốn thêm ~1,4 lời gọi/câu. Tôi chỉ đầu tư **compiled wiki** khi tài liệu có mâu thuẫn cần phát hiện định kỳ (wiki là hệ thống duy nhất đạt 100% ở câu conflict) và khi ngân sách index một lần được chấp nhận. Tôi **không** dùng GraphRAG dạng này cho QA tra cứu: recall 0,73 và accuracy 68% thấp hơn flat có ý nghĩa thống kê, vì bước textualize xếp hạng trang theo fact chứ không theo câu hỏi. Nếu cần graph, tôi sẽ sửa hai điểm trước: (i) xếp hạng trang bằng BM25 trong subgraph, (ii) thêm kiểm tra head≠tail và cạnh đối xứng khi trích triple.
