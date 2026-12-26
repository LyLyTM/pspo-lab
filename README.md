# pspo-lab

Mô hình exact (phân số `Fraction`, không Monte Carlo, thư viện chuẩn
thuần) về câu hỏi: **khi nào một shield an toàn dùng lúc huấn luyện
thật sự "nội hoá" được vào policy, để triển khai greedy không cần
shield mà vẫn an toàn tuyệt đối — và điều gì phá vỡ bảo đảm đó?**

Lấy cảm hứng từ abstract của *Provably Safe Policy Optimisation:
Formal Safety Guarantees for Greedy Policy Deployment without
Test-Time Shielding* (Anisimov, Wicker, Belardinelli,
arXiv:2612.38014, nộp 22/12/2026). Lab này chỉ đọc abstract, **không
tái lập** sáu benchmark safe RL của tác giả (khẳng định của tác giả:
PSPO nội hoá shield vào tham số policy, bảo đảm hình thức policy
greedy an toàn khi triển khai không cần shield, độ trễ test thấp hơn
shielding, reward cạnh tranh). Mọi số dưới đây là của mô hình tự hình
thức hoá trong repo này.

## Mô hình

- MDP lưới 4×4, 4 hành động (không có "stay" — có stay miễn phí thì
  mọi trạng thái đều tầm thường an toàn và shield vô nghĩa), trượt
  vuông góc với xác suất `slip` (mặc định 1/5), hazard và goal hấp
  thụ, thưởng +1 khi vào goal, chi phí bước 1/20, horizon hữu hạn
  `H = 14`. Mọi kỳ vọng/xác suất tính exact bằng DP ngược `Fraction`.
- **Shield một bước**: hành động được phép nếu toàn bộ support của nó
  tránh hazard. **Shield vùng thắng (winning region)**: hành động
  được phép nếu support nằm trọn trong tập W lớn nhất mà từ đó an
  toàn duy trì được mãi mãi (điểm cố định lớn nhất). Triển khai có
  shield: đề xuất ngoài tập cho phép bị ghi đè bằng hành động cho
  phép tốt nhất — shield phải kiểm tra mỗi bước.
- **Nội hoá ngây thơ**: bảng điểm Q(s,a) học dưới shield nên chỉ hành
  động đã thực thi (được phép) mới được cập nhật; hành động bị cấm
  giữ nguyên giá trị khởi tạo `q0`. Triển khai greedy không shield.
- **Nội hoá kiểu PSPO**: đề xuất bị ghi đè bị phạt (điểm của hành
  động bị cấm = `q0 − penalty`), hoặc tương đương: mọi hành động bị
  cấm thấp hơn hành động cho phép tốt nhất một **margin** cố định.
- Đối chiếu: phạt Lagrangian λ mỗi lần vào hazard, triển khai
  epsilon-greedy/rank-softmax, nhiễu điểm số đối kháng (sai số xấp xỉ
  hàm), hazard mới xuất hiện lúc triển khai, aliasing quan sát
  (bảng điểm chỉ thấy hàng/cột/góc phần tư/parity), census toàn bộ vị
  trí hazard.

## Phát hiện chính (exact)

- **Shield một bước không hợp thành được**: layout mặc định, policy
  tối ưu dưới shield một bước vẫn `P(unsafe) = 0,2380` (nó đi vào
  bẫy mà bước sau không còn hành động an toàn); shield vùng thắng
  cho `P(unsafe) = 0` exact. Census: shield một bước rò ở 27/90
  layout 2 hazard và 217/338 layout 3 hazard (điều kiện start ∈ W).
  "Shield" chỉ có bảo đảm khi nó là shield vùng thắng.
- **Giá của an toàn cao và policy không ràng buộc luôn không an
  toàn**: census 2 hazard, policy greedy không ràng buộc vi phạm ở
  90/90 layout (3 hazard: 338/338), giá an toàn trung bình 0,5652
  (3 hazard: 0,8902) trên thang thưởng goal = 1; P(goal) tụt
  0,8667 → 0,5189 (3 hazard: 0,7569 → 0,1931).
- **Nội hoá ngây thơ sụp vì giá trị khởi tạo, không vì học kém**:
  hành động bị cấm chưa bao giờ được thực thi nên giữ `q0`; với
  `q0 = 1` triển khai greedy vi phạm `P = 0,9895`, và ngay cả
  `q0 = 0` vẫn 0,9464 — vì giá trị an toàn tối ưu âm (chi phí bước,
  P(goal) thấp) nên 0 đã là "lạc quan". Census: `q0 = 0` không an
  toàn ở 90/90 và 338/338 layout. Ngưỡng đủ là
  `q0 < min max_{a cho phép} Q` (layout mặc định −0,6844; trung vị
  census −0,4859/−0,6747). Nội hoá chỉ an toàn khi khởi tạo đủ bi
  quan so với giá trị an toàn — một điều kiện về thang điểm, không
  phải về chất lượng học.
- **Phạt can thiệp / margin sửa được, và margin là đại lượng chịu
  lực**: phạt đề xuất bị ghi đè đủ lớn (≥ 2 khi `q0 = 1` ở layout
  mặc định) khôi phục đúng policy shield tối ưu, reward bằng hệt,
  số lần kiểm tra shield mỗi episode 13,9710 → 0 (kỳ vọng ghi đè khi
  còn shield: 11,6675 — đề xuất không ràng buộc bị ghi đè gần như
  mọi bước). Với margin m, nhiễu điểm đối kháng ε < m/2 giữ an toàn
  tuyệt đối, ε = m/2 đã vỡ do phá hoà (P = 0,3020), ε = m sụp về
  0,9895. Chứng chỉ greedy là một bất đẳng thức margin, không phải
  tính chất của riêng argmax.
- **Lagrangian không cho bảo đảm ở λ vừa phải**: λ = 4 (gấp 4 lần
  thưởng goal) vẫn `P(unsafe) = 0,0630`, λ = 16 còn 0,0058 ở layout
  mặc định. Census 2 hazard: λ đầu tiên trên lưới cho an toàn exact
  tập trung ở 8 (65/90) và 16–32 (17/90), 7/90 chưa an toàn ở
  λ = 32; khi đạt an toàn thì reward bằng tối ưu shield (không có
  duality gap trong census này) — cái giá là λ phải lớn hơn thang
  thưởng một bậc độ lớn và không có chứng chỉ hữu hạn nào báo trước
  ngưỡng.
- **Bảo đảm chỉ đúng cho greedy**: cùng bảng điểm nội hoá margin
  1/2, epsilon-greedy ε = 0,05 đã `P(unsafe) = 0,1336`, ε = 0,25 là
  0,4950; rank-softmax tỉ lệ 1/16 cho 0,1601. Bất kỳ độ ngẫu nhiên
  nào lúc triển khai cũng phá bảo đảm hình thức — đúng như tên bài
  báo nhấn mạnh "greedy deployment".
- **Chứng chỉ không chuyển giao qua thay đổi môi trường**: thêm một
  hazard lúc triển khai (census 1.080 ca từ layout 2 hazard), policy
  nội hoá không an toàn ở 1.008/1.080 ca (P trung bình 0,3633) và
  shield cũ (stale) cũng vậy hệt; shield tính lại theo môi trường
  mới an toàn 0/1.080. Ngược lại, thay đổi độ lớn slip (0,2 → 0,5)
  không phá gì: vùng thắng chỉ phụ thuộc **support** của động lực
  học, không phụ thuộc xác suất — bảo đảm là tính chất của support.
- **Aliasing quan sát phá nội hoá**: bảng điểm chỉ thấy hàng không
  an toàn ở 44/90 layout census, chỉ thấy góc phần tư 69/90; ở
  layout mặc định aliasing hàng/cột an toàn nhưng P(goal) = 0 (đứng
  im an toàn), parity vi phạm 0,2881. Không có margin nào cứu được
  khi hai trạng thái cùng quan sát cần hành động an toàn khác nhau.
- **Bảo đảm có thể không tồn tại**: start ∉ W ở 1/91 layout 2
  hazard, 26/364 layout 3 hazard, 271/1.001 layout 4 hazard; ngoài
  W, P(unsafe) tối thiểu khả thi trung bình 0,7712/0,3765/0,2074 —
  không shield hay nội hoá nào tạo được bảo đảm ở đó.
- **Shield lúc huấn luyện mua an toàn khám phá**: epsilon-greedy
  ε = 1 (đề xuất ngẫu nhiên hoàn toàn) vi phạm 0,8216 không shield,
  0 exact có shield, reward shielded chỉ thấp hơn tối ưu shield
  ~0,01. Đây là phần "safe exploration" của PSPO, và nó tách bạch
  với câu hỏi nội hoá.

## Chạy

```bash
python3 -m unittest discover -s tests -v   # 20 test
python3 -m benchmarks.run_benchmarks       # 10 bảng exact, ~70 giây
```

## Giới hạn

- Bảng điểm Q theo (t, s, a) liệt kê được, không phải mạng nơ-ron;
  "học dưới shield" được mô hình hoá ở điểm hội tụ (hành động cho
  phép mang giá trị tối ưu shield exact, hành động bị cấm giữ `q0`
  trừ phạt can thiệp). Động lực học huấn luyện thật (cập nhật từng
  phần, xấp xỉ hàm, replay) có thể để lại margin âm ở một số trạng
  thái — bảng 4 đo đúng độ nhạy đó nhưng không mô phỏng quá trình
  học.
- Lưới 4×4, horizon 14, một goal/một loại hazard; shield vùng thắng
  tính exact bằng điểm cố định — ở quy mô lớn shield tự nó là bài
  toán khó, lab này chỉ tách cơ chế nội hoá khỏi cơ chế shield.
- Độ trễ đo bằng số lần kiểm tra shield kỳ vọng, không phải thời
  gian thật.

## English summary

Exact (Fraction, no Monte Carlo, stdlib-only) grid-MDP study of shield
internalisation, inspired by the abstract of arXiv:2612.38014 (PSPO);
the paper's benchmarks are not reproduced. Findings: a one-step shield
does not compose (P(unsafe)=0.2380 on the default layout, leaks in
217/338 three-hazard layouts) while a winning-region shield is exactly
safe; naive internalisation collapses because never-executed forbidden
actions keep their initial value q0 — even q0=0 is optimistic relative
to negative safe values (unsafe in 338/338 census layouts, P=0.9464
default); an intervention penalty / score margin restores the shielded
policy exactly with zero test-time checks, and the margin is the
load-bearing quantity (adversarial score noise eps<m/2 is safe,
eps=m/2 already breaks via tie-breaking); Lagrangian penalties need
lambda roughly an order of magnitude above the reward scale before
exact safety appears (7/90 layouts still unsafe at lambda=32); any
stochastic deployment (epsilon-greedy, softmax) voids the greedy
guarantee; the certificate does not transfer to a new hazard
(1008/1080 shifts unsafe, stale shield identical, recomputed shield
0/1080) but is invariant to slip magnitude because the winning region
depends only on the dynamics' support; observation aliasing breaks
internalisation (44-69/90 layouts); and outside the winning region no
guarantee exists at all.
