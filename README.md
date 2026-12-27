# budgetmix-lab

Mô hình exact nhỏ của **phân bổ hỗn hợp demonstration theo ngân sách**
(budget-aware data mixture allocation) cho policy hill climbing: mỗi
bước thu thập có ngân sách giới hạn, các nguồn demonstration (mô
phỏng rẻ, người mới, chuyên gia đắt) khác nhau về chi phí và lợi ích
học cho từng task, và một surrogate dự đoán hỗn hợp nào đưa mọi task
tới mục tiêu với tổng chi phí thấp nhất. Lấy cảm hứng từ abstract của
*What Should We Collect Next? Budget-Aware Data Mixture Allocation
for Policy Hill Climbing* (BudgetMix, arXiv:2612.39999, nộp
23/12/2026).

Lab này **không tái lập** môi trường, robot hay số liệu của bài báo
(chỉ đọc abstract). Nó hình thức hoá chính cơ chế trong số học hữu
tỉ exact (`Fraction`, thư viện chuẩn thuần):

- **Task**: plateau `P`, thang `K`, mục tiêu; với `x` demonstration
  hiệu dụng, tỉ lệ thành công là đường cong bão hoà `P·x/(x+K)`.
- **Nguồn**: chi phí mỗi demo và ma trận lợi ích chuyển giao
  `benefit[s][t]` (có thể bằng 0 hoặc âm — giao thoa).
- **Chính sách**: DP/liệt kê exact (hỗn hợp rẻ nhất đạt mọi mục
  tiêu, hoặc tốt nhất dưới ngân sách), greedy marginal-gain-per-cost
  với utility capped/min-ratio/uncapped, uniform theo chi tiêu/số
  lượng, chỉ một nguồn; hill climbing theo bước với ngân sách mỗi
  bước, surrogate sai số tĩnh hoặc thích ứng dần.

Instance chính: 3 task × 3 nguồn (mô phỏng chi phí 1 không chuyển
giao sang task 3, novice chi phí 3, expert chi phí 6 mạnh ở task 3),
mục tiêu cần `x = (4, 12, 14)` demo hiệu dụng.

## Chạy

```bash
python3 -m unittest discover -s tests   # 28 test
python3 -m benchmarks.run               # 10 bảng exact (~29 giây)
```

## Phát hiện chính (exact, trong mô hình này)

1. **Phân bổ theo ngân sách tiết kiệm thật, nhưng "một nửa" phụ
   thuộc cấu trúc.** Instance chính: DP tối ưu 57, greedy 61,
   uniform-spend 82 (tỉ lệ 0,695), uniform-count 60 — uniform-count
   gần tối ưu chỉ vì tỉ lệ hỗn hợp tối ưu tình cờ gần đều. Khi mọi
   nguồn chuyển giao như nhau (generalist), DP 28 so uniform-spend
   55 và uniform-count 91: nguồn rẻ nhất thống trị hoàn toàn và
   uniform lãng phí gấp 2–3,25 lần. Census 108 instance: DP/uniform
   trung bình 0,665, thấp nhất 0,455.
2. **Greedy gần tối ưu về chi phí nhưng hiếm khi tối ưu.** Census
   108 instance: greedy capped/cost tối ưu chỉ 3/108, gap trung
   bình 3,23, tối đa 8; uniform-spend gap trung bình 25,71, tối đa
   64. Dưới ngân sách chặt greedy còn bỏ đói task khó: ngân sách 6
   greedy mua toàn mô phỏng rẻ, min-ratio = 0, trong khi DP đạt
   0,3036.
3. **Utility lập kế hoạch quyết định kết quả hơn thuật toán.**
   Utility uncapped thưởng vượt mục tiêu nên greedy tốn 87 (mua 39
   demo mô phỏng đẩy task dễ lên ratio >1,3); capped tốn 61.
   Tối ưu tổng thành công/sum bỏ đói task khó nhất (ngân sách 48:
   ratio task dễ 1,389, task khó 0,883), capped ở giữa (0,944),
   min-ratio cân bằng nhất (0,963) nhưng capped-utility thấp hơn.
4. **Hỗn hợp tối ưu đổi chế độ theo ngưỡng chi phí, uniform thì
   không.** Expert đắt dần: chi phí ≤4 novice bị loại khỏi hỗn hợp
   tối ưu, 5–8 dùng cả ba nguồn, 10 mô phỏng bị loại, ≥14 expert bị
   bỏ hẳn và chi phí tối ưu bão hoà ở 84; uniform-spend vẫn mua
   expert nên chi phí tăng tới 154 ở giá 20 (tỉ lệ DP/uniform
   0,545). Novice đắt từ 4 trở đi cũng bị loại, chi phí bão hoà 59.
5. **Mục tiêu gần plateau làm chi phí nổ.** Mục tiêu bằng f·plateau:
   chi phí tối ưu 15 (f=0,5) → 35 (0,7) → 132 (0,9) → 277 (0,95);
   mục tiêu trên plateau không khả thi ở bất kỳ chi phí nào. Phần
   đắt nhất của hill climbing là đoạn cuối tiến tới plateau.
6. **Chuyển giao âm tạo vùng chết cho greedy.** Mô phỏng gây giao
   thoa −1/2 lên task 3: DP vẫn đạt mục tiêu với 58, nhưng greedy
   mua 24 demo mô phỏng rồi kẹt — mọi demo tiếp theo đều có marginal
   gain bằng 0 vì task 3 còn dưới 0 và hai task kia đã cap.
   Uniform-spend không bao giờ đạt mục tiêu (giao thoa tích luỹ),
   uniform-count đạt ở 70.
7. **Surrogate lạc quan nguy hiểm hơn bi quan.** Sai số tĩnh trong
   hill climbing (bước 12): đánh giá quá cao bất kỳ nguồn nào
   (×2) khiến việc thu thập dừng sớm và **không đạt mục tiêu**;
   đánh giá thấp expert (/2) chỉ làm tốn 90 thay vì 60 vì không bao
   giờ mua expert. Surrogate thích ứng (sai số giảm một nửa mỗi lần
   refit) cứu mọi trường hợp; refit từng demo đưa chi phí về đúng
   mức surrogate thật 60, refit từng bước còn 60–66.
8. **Ngân sách mỗi bước không đơn điệu.** Bước 3 rẻ hơn giá expert
   (6) nên expert bị loại hoàn toàn: greedy 90, uniform 168. Bước
   6–36: greedy 60. Bước 60–120: greedy lấp đầy bước cuối nên tốn
   64/61, DP-theo-bước khôi phục tối ưu một-lần 57, còn uniform tệ
   dần theo bước lớn (120) vì luôn lấp đầy ngân sách bước. Mang
   ngân sách thừa sang bước sau không đổi kết quả ở instance này.
9. **Dữ liệu warm-start chỉ có giá trị ở task bottleneck.** Có sẵn
   đủ demo hiệu dụng cho task 1 không tiết kiệm đồng nào (57, cùng
   hỗn hợp — mô phỏng vẫn được mua vì chuyển giao sang task 2);
   đủ cho task 3 tiết kiệm 57→24. Decay dữ liệu (shift phân phối)
   biến bài toán thành chi phí duy trì: giữ mục tiêu 8 bước tốn
   54/103/171/247 với decay 9/10, 4/5, 2/3, 1/2 (greedy; DP rẻ hơn
   khoảng 6–9%).
10. **Đánh giá thành công lệch làm lệch điểm dừng.** Đánh giá lạc
    quan +10% dừng ở chi phí 49 với min-ratio thật 0,944 (chưa đạt);
    đánh giá bi quan −20% không làm tốn thêm dưới utility capped
    (61, cap bảo vệ), nhưng dưới utility uncapped/min-ratio chi phí
    phình tới 190–400 vì không có điểm bão hoà để dừng.

## English summary

Exact rational toy model of budget-aware demonstration mixture
allocation for policy hill climbing (arXiv:2612.39999, abstract only;
no reproduction of the paper's environments or numbers). Three tasks
with saturating success curves `P*x/(x+K)` and three demonstration
sources differing in cost and per-task transfer. The exact optimum
costs 57 vs 82 for uniform spend (ratio 0.70; 0.51 when sources are
generalists, census mean 0.67 over 108 instances). Greedy
marginal-gain-per-cost is near-optimal in cost but optimal in only
3/108 census instances and starves the hardest task at tight
budgets; uncapped planning utility overshoots badly (87). Optimal
mixtures switch regimes at source-cost thresholds and saturate once
a source is priced out, while uniform allocation keeps buying it.
Targets near the plateau make cost explode (15 at f=0.5 to 277 at
f=0.95); negative transfer creates a zero-gradient dead zone that
traps greedy; an optimistic surrogate stops collection before
targets are met, while an adaptive surrogate recovers; per-step
budgets below the expert's price exclude it entirely, and large
steps make uniform allocation worse. All results are exact
`Fraction` computations with unit tests.

## Giấy phép

MIT — xem `LICENSE`.
