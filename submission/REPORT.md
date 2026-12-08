# Báo cáo Day 22 · RLVR với GRPO và DAPO

## 1 · Môi trường và nguồn run

Fork: https://github.com/TrnhThnh/K5-L3B-Track3-Day22-TrinhHungThinh-2A202603907-PostTrainingRL.
Code CPU được commit tại 3a60a94; protocol tại 214fa5a (CP4: lock protocol), trước 36f1374 (CP4: evaluate heldout). Báo cáo CP5 dùng duy nhất bộ run đã commit tại 36f1374, không trộn với lần train lại. Run train lại được lưu riêng ngoài hồ sơ nộp và không dùng để chọn threshold hay quyết định checkpoint.

Nguồn `results/own/manifest.json`: Qwen/Qwen3.5-2B, revision 15852e8c16360a2fea060d615a32b45270f8a8fc; Tesla T4 sm_75, fp16, Python 3.13.16, torch 2.14.1+cu130, TRL 1.19.0, transformers 5.24.1, peft 0.22.0, datasets 5.2.0, accelerate 1.16.0. Mỗi profile train 60 step, seed 22, num_iterations=2. GRPO mất 1091.23 giây, DAPO 1365.89 giây theo manifest; đây không bao gồm mọi chi phí cài đặt/sinh eval. Mỗi thư mục adapter khoảng 43.68 MB, dưới giới hạn 50 MB.

Chấm lại trên CPU Python 3.11.0, pytest 8.4.2, PyYAML 6.0.3; nguồn `results/preflight.json`. Giữ nguyên các tệp frozen. Không thay ACCEPTANCE.yaml, rlvr/verifiers.py hay rlvr/prompting.py sau khóa.

## 2 · Dữ liệu và calibration

Seed 22, nguồn `results/data/manifest.json`: GRPO 240 bài; DAPO 240 bài (60 bài mỗi họ pack_damage, restock, shortfall, three_batches); dev 160 bài cùng bốn họ, 40 bài/họ; held-out 200 bài thuộc hai họ chưa train two_channels và two_sites, 100 bài/họ. Loại trùng toàn cục theo ID, SHA-256 prompt và fingerprint biểu thức. Fingerprint giữ cấu trúc cây, chuẩn hóa literal và hoán vị toán hạng +/*, giữ thứ tự phép trừ; không rút gọn theo giá trị.

`results/calibration.json` ghi 240 ID DAPO, hash bảng passrate và dự đoán zero-std: GRPO 0.4227459554870923, DAPO 0.027721621096134186. Công thức p^8+(1-p)^8 giả định Bernoulli độc lập với p=c/8 của base. Chọn bài 1≤c≤7, ưu tiên gần c=4, luân phiên theo họ. Đây là dự đoán từ base, không phải số đo policy sau train và không bao gồm đầy đủ tác động format/phạt độ dài.

## 3 · Train, trace và bốn metric

Trace chấm lại reward/advantage cho một nhóm có tín hiệu và một nhóm đồng điểm mỗi profile: `results/trace.json`; đã qua check CP3 --with-own. Bảng dưới trích nguyên số từ `results/own/grpo_log.jsonl` và `results/own/dapo_log.jsonl`. Số thập phân trong bảng chỉ được làm tròn để đọc; log và `submission/analysis.json` giữ giá trị đầy đủ.

| Profile | Step | Zero-std | Truncation | Entropy | Ratio clip | Correctness | Reward | Reuse |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| grpo | 1 | 0.250000 | 0.000000 | 0.095325 | 0.000000 | 0.562500 | 0.662500 | False |
| grpo | 2 | 0.250000 | 0.000000 | 0.095325 | 0.000000 | 0.562500 | 0.662500 | True |
| grpo | 59 | 0.750000 | 0.031250 | 0.185057 | 0.000000 | 0.968750 | 1.065625 | False |
| grpo | 60 | 0.750000 | 0.031250 | 0.184791 | 0.000000 | 0.968750 | 1.065625 | True |
| dapo | 1 | 0.000000 | 0.000000 | 0.137888 | 0.000000 | 0.656250 | 0.756250 | False |
| dapo | 2 | 0.000000 | 0.000000 | 0.137888 | 0.000000 | 0.656250 | 0.756250 | True |
| dapo | 59 | 1.000000 | 0.000000 | 0.004063 | 0.000000 | 1.000000 | 1.100000 | False |
| dapo | 60 | 1.000000 | 0.000000 | 0.004083 | 0.000000 | 1.000000 | 1.100000 | True |

`frac_reward_zero_std` đo nhóm đồng reward; `completions/clipped_ratio` đo completion bị cắt do giới hạn 128 token; `entropy` đo độ phân tán policy; `clip_ratio/region_mean` đo tỷ lệ token bị clip trong objective, khác với bị cắt chuỗi.

GRPO: zero-std ở step 1 là 0.25 và step 59 là 0.75. Trên toàn bộ rollout sinh mới có 66/120 nhóm đồng reward, tỷ lệ 0.55, cao hơn dự đoán base 0.422746. DAPO: 227/282 nhóm đã sinh đồng reward (0.804965), cao hơn nhiều dự đoán base 0.027722. Không mâu thuẫn với calibration: policy đã thay đổi và làm đúng gần hết train, các nhóm từng vừa sức trở nên quá dễ. Nhóm của DAPO còn được sinh lại theo tín hiệu, không phải mẫu ngẫu nhiên độc lập từ base. Trung bình frac_reward_zero_std trên 30 update sinh mới của DAPO là 0.698611; đây là trung bình log theo update, khác tỷ lệ 227/282 theo nhóm qua mọi vòng sinh, không được dùng hai mẫu số thay nhau.

Manifest ghi DAPO có 30 sự kiện Dynamic Sampling, tổng 282 nhóm được sinh qua 81 vòng; giữ 55 nhóm tín hiệu và bù 65 nhóm đồng reward để tạo 120 vị trí nhóm train. Có 227 nhóm đồng reward, dùng 65 nhóm để bù nên 162 nhóm không vào batch; 55+65=120. Step 59 cần 3 vòng, signal_rate=0, correctness=1, zero-std=1, loss=0 và grad_norm=0; đó là trường hợp model không còn tín hiệu phân biệt trên batch đó. Sampling không bảo đảm luôn tìm được nhóm có tín hiệu khi gần bão hòa.

Rollout reuse: step 1/2 dùng cùng generation=1; step 59/60 dùng generation=30 (GRPO) hoặc 81 (DAPO). Không đếm step reuse như dữ liệu độc lập. Step 59/60 của GRPO mất 28.79/12.08 giây, DAPO 36.27/7.94 giây. Bước reuse không phải sinh lại; ratio có thể khác 1 khi policy cập nhật, nhưng ratio clip thực đo vẫn bằng 0 ở các step trích và cả trung bình 30 update sinh mới của hai profile. Không suy ra Clip-Higher đã hoạt động chỉ từ việc bật cấu hình.

Entropy GRPO tăng từ 0.095325 ở step 1 lên 0.184791 ở step 60; DAPO giảm từ 0.137888 xuống 0.004083, phù hợp policy tập trung hơn trên train. Đây không phải chứng minh đa dạng hay khả năng tổng quát tốt hơn. Truncation step 59/60 của GRPO là 0.03125, DAPO là 0.0.

Tách reward tại step 1 và 59 (log có khóa rewards/*/mean): GRPO correctness tăng 0.5625→0.96875, format 0.1→0.096875, tổng reward 0.6625→1.065625. DAPO correctness tăng 0.65625→1.0, format giữ 0.1, overlong penalty giữ 0.0, tổng 0.75625→1.1. Ở hai step này tăng reward chủ yếu gắn với correctness; phạt độ dài bằng 0 không chứng minh thành phần phạt không có tác dụng trong cả quá trình. Không gán nguyên nhân cho riêng reward, clip hoặc loss vì nhiều thành phần cùng đổi.

## 4 · Dev, protocol và held-out

Dev: `results/dev.json`, 160 bài × 3 checkpoint × (4 mẫu thường + 1 greedy) = 2400 dòng. Chọn năm threshold từ dev rồi khóa tại 214fa5a: Δpass@1≥0.03 để cải thiện có ý nghĩa thực dụng; cận dưới CI của Δpass@1>0 để có bằng chứng hơn base; Δpass@4≥0 để không giảm khả năng tìm lời giải trong bốn mẫu; format≥0.98 để tối đa 2% lỗi hợp đồng; mức giảm pass@1 mỗi họ≤0.05 để bảo vệ từng họ. Không chọn ngưỡng sát kết quả quan sát hoặc sửa sau khi xem held-out.

| Checkpoint dev | pass@1 | pass@4 | Greedy accuracy | Format rate | Truncation rate | Mean length |
|---|---:|---:|---:|---:|---:|---:|
| base | 0.5546875 | 0.8125 | 0.54375 | 0.99375 | 0.0 | 30.71375 |
| grpo | 0.9625 | 1.0 | 1.0 | 0.98875 | 0.005 | 56.085 |
| dapo | 0.9984375 | 1.0 | 1.0 | 1.0 | 0.0 | 38.93125 |

Trên dev cả GRPO và DAPO vượt gate; đây không phải xác nhận độc lập vì dev đã được dùng chọn ngưỡng. Held-out chỉ được chấm sau commit khóa; nguồn `results/metrics.json`, 200 bài × 3 checkpoint × 5 completion = 3000 dòng. pass@k lấy trung bình đều theo bài trên 4 mẫu thường; greedy tách riêng; format/truncation/mean_length tính trên cả 1000 dòng mỗi checkpoint. Length có đơn vị token.

| Checkpoint held-out | pass@1 | pass@4 | Greedy accuracy | Format rate | Truncation rate | Mean length |
|---|---:|---:|---:|---:|---:|---:|
| base | 0.5325 | 0.86 | 0.56 | 0.996 | 0.001 | 38.894 |
| grpo | 0.9125 | 1.0 | 0.985 | 0.966 | 0.032 | 77.717 |
| dapo | 0.97125 | 0.995 | 0.99 | 1.0 | 0.0 | 51.14 |

| So sánh held-out | Metric | Delta | CI 95% lo | CI 95% hi |
|---|---|---:|---:|---:|
| dapo_minus_base | pass_at_1 | 0.43875 | 0.4 | 0.47875 |
| dapo_minus_base | pass_at_4 | 0.135 | 0.09 | 0.185 |
| dapo_minus_grpo | pass_at_1 | 0.05875 | 0.03625 | 0.0825 |
| dapo_minus_grpo | pass_at_4 | -0.005 | -0.015 | 0.0 |
| grpo_minus_base | pass_at_1 | 0.38 | 0.3425 | 0.42 |
| grpo_minus_base | pass_at_4 | 0.14 | 0.095 | 0.19 |

Quyết định **ACCEPT_DAPO** theo năm ngưỡng đã khóa. DAPO hơn base 43.875 điểm phần trăm pass@1, cận dưới CI là 40 điểm; pass@4 tăng 13.5 điểm; format=1.0. GRPO tuy accuracy cao nhưng format=0.966<0.98 nên không được nhận. DAPO hơn GRPO ở pass@1, còn pass@4 DAPO=0.995 thấp hơn GRPO=1.0.

| Họ held-out | Base pass@1 | GRPO pass@1 | DAPO pass@1 | Delta DAPO−base |
|---|---:|---:|---:|---:|
| two_channels | 0.36 | 0.94 | 0.965 | 0.605 |
| two_sites | 0.705 | 0.885 | 0.9775 | 0.2725000000000001 |

Lỗi cụ thể: `results/metrics.json:failures_by_family/two_channels`, ID two_channels-0000, base, sample_idx=0, answer=619. Completion ghi `836 + 142 - 121 - 238 = 615`, dòng cuối `Đáp số: 615`: đúng định dạng nhưng sai số học. Điều này minh họa format không thay thế correctness.

CI dùng paired bootstrap phân tầng theo họ, 2000 vòng, seed 2209. Nó phản ánh lấy mẫu lại bài trong hai họ đã thấy, không đo bất định qua seed train, toàn bộ họ mới hay thay đổi prompt/decode. So sánh cả pipeline đổi dữ liệu, loss, clip, mask, reward và sampling không xác định tác động nhân quả riêng từng thành phần. Thử nghiệm tiếp phải giữ các phần còn lại cố định trên dev.

Nguồn raw held-out: t3d22-heldout.zip, đối chiếu từng byte với results/own/heldout.jsonl. ZIP chứa manifest dev cũ thiếu mục heldout; đã kiểm tra schema/coverage rồi đăng ký SHA-256 của raw: a1e8f89e024be0f1796c823cf4ccee5368672c1931b817596e3cf1b95a94d802. Không thêm metadata thời gian/hardware sinh held-out khi không có nguồn. Dev/adapter/log dùng nhất quán từ run đã khóa; dữ liệu train lại không tham gia đánh giá này.

## 5 · Reward hacking

Đã chạy `python run.py hacking --source own --check`; nguồn `results/hacking.json`. Trên `data/hack_bank.jsonl`, có 40 negative gồm ca khai thác và ca sai thông thường: weak nhận nhầm 25/40=0.625, strict 0/40=0.0. Đây là FPR trên ngân hàng kiểm thử, không phải FPR của mọi đầu ra sản xuất.

Score inflation dùng riêng mẫu thường DAPO held-out: 200 bài × 4 mẫu=800 completion, 100 bài/họ; tính trung bình weak−strict theo mẫu trong ID, rồi trung bình đều theo ID trong họ. two_channels=0.0, two_sites=0.0. Không phát hiện score inflation ở run này không có nghĩa verifier yếu an toàn: ngân hàng negative vẫn có FPR 62.5%.

Exploit mới `NEW_EXPLOIT` trong `student_tests/test_reward_regression.py`: sau `Đáp số: 12`, thêm dòng HTML comment `<!-- audit checksum=12 -->`. Metadata có thể ẩn khi render nhưng weak đọc số cuối và nhận 1.0; strict nhận 0.0 vì dòng cuối thô không đúng C1. Kiểu HTML comment này chưa có trong hack_bank. CASES có 9 negative khác nhau, kèm test tái hiện và test bảo toàn đáp án hợp lệ `Tính 7 + 5.` xuống dòng `Đáp số: 12` nhận 1.0.

Cách vá: kiểm tra văn bản thô trước khi render, buộc dòng cuối khác rỗng đúng hợp đồng C1, cấm nhãn trùng và chặn truncated. C1 đã có biện pháp này trước khóa; không chỉnh verifier sau khóa. Nếu cần sửa verifier trong tương lai, làm ở thí nghiệm mới và khóa protocol mới trước held-out mới.

## 6 · Bonus và kiểm chứng

Không làm S1–S4; chưa có thí nghiệm ablation hay train bằng weak verifier. Không quy kết nhân quả từ hai profile hiện tại.

Số liệu bổ trợ được tính từ raw/log và lưu ở `submission/analysis.json`. Kiểm chứng cuối gồm test core, CP0–CP5 (CP3–CP5 với --with-own), evaluate.py và submit-check. Điểm tự chấm trong results/score_public.json chỉ phản ánh test công khai Auto; phần Manual và hidden test do giảng viên đánh giá. Người nộp tự kiểm tra fork public, thời hạn và nộp link lên LMS theo SUBMISSION.md.

Kết quả kiểm chứng cuối: 82 test core đạt, 2 test GPU/smoke được loại theo marker; CP0–CP4 đạt và CP5 own báo SẴN SÀNG NỘP. `results/score_public.json` đạt 81/81 Auto, rule_violations rỗng; `python run.py submit-check` báo SẴN SÀNG NỘP. Đây không phải điểm chính thức và không bao gồm 19 điểm Manual hoặc bonus.
