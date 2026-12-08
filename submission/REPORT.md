# Báo cáo Day 22

| Mục | Nội dung (kèm tệp, step hoặc ID làm nguồn) |
|---|---|
| 1 · Môi trường: link fork, commit, GPU (hoặc chỉ CPU), phiên bản Python và TRL | Fork: https://github.com/TrnhThnh/K5-L3B-Track3-Day22-TrinhHungThinh-2A202603907-PostTrainingRL. Bản CPU trên nền commit bee2e9cfeac04dd42ee39391a944e5345c8478c5; commit hoàn thiện xem lịch sử Git. Python 3.11.0, pytest 8.4.2, PyYAML 6.0.3 (results/preflight.json). Đã nhập run GPU own và adapter; check-run và trace đạt, xem results/own/manifest.json. Môi trường CPU nêu trên là môi trường chấm lại. |
| 2 · Dữ liệu và calibration (240 ID, dự đoán zero-std) | Seed 22. results/data/manifest.json: GRPO 240 bài; DAPO 240 bài, 60 bài mỗi họ train; dev 160 bài; held-out 200 bài thuộc hai họ riêng. results/calibration.json chứa 240 ID và hash calibration. Zero-std dự đoán trung bình trên 240 ID: GRPO 0.4227459554870923 (42.27%), DAPO 0.027721621096134186 (2.77%). Đây là dự đoán từ p=c/8 với 8 lượt độc lập, không phải số đo train. Fingerprint giữ cấu trúc cây, chuẩn hóa literal và toán hạng giao hoán; loại trùng ID, prompt và biểu thức trên toàn bộ split. |
| 3 · Trace và 4 metric train của mỗi profile; so `frac_reward_zero_std` với dự đoán; giải thích rollout reuse | Đã có log GPU own và trace hợp lệ; phân tích chi tiết metric train sẽ cập nhật ở CP5. Cần trích bốn metric frac_reward_zero_std, completions/clipped_ratio, entropy, clip_ratio/region_mean tại ít nhất hai step từ log thật, kèm reward và correctness. Zero-std đo nhóm đồng điểm; clipped_ratio đo completion chạm giới hạn; entropy đo độ đa dạng policy; region_mean đo tỷ lệ token bị clip bởi objective. Đối chiếu zero-std với dự đoán mục 2. num_iterations=2 tái dùng cùng rollout cho hai lần cập nhật; ratio thay đổi khi policy đổi và clip giới hạn cập nhật. Correctness 0/1, format 0/0.1; DAPO thêm phạt từ 0 đến -1 trong vùng 112–128 token. Reward tăng riêng chưa chứng minh tính toán đúng hơn. |
| 4 · Dev và threshold đã chọn; bảng ba checkpoint (base, GRPO, DAPO); CI; quyết định; một lỗi cụ thể theo ID; giới hạn của CI; giới hạn khi hai model khác nhau nhiều thứ cùng lúc | Đã đánh giá dev và held-out own sau commit khóa 214fa5a. Kết quả held-out: ACCEPT_DAPO; nguồn results/metrics.json. Bảng và CI bên dưới; năm threshold giữ nguyên trong ACCEPTANCE.yaml. Paired bootstrap không bao quát biến thiên giữa seed train hoặc họ chưa quan sát; thay nhiều thành phần chỉ cho phép so cả pipeline. |
| 5 · FPR, score inflation, exploit mới, cách vá (mô tả ở đây, không sửa `rlvr/verifiers.py` sau khi lock protocol), và ví dụ câu trả lời đúng vẫn được chấm đúng | Trên data/hack_bank.jsonl, kiểm bằng tests/test_cp5_hacking.py: weak FPR=25/40=62.5%, strict=0/40=0%; mẫu số là mọi negative. Inflation held-out own: CHƯA ĐO vì chưa có completion GPU. NEW_EXPLOIT trong student_tests/test_reward_regression.py thêm HTML comment <!-- audit checksum=12 --> sau dòng Đáp số: 12; weak đọc số trong metadata ẩn và nhận, C1 loại vì dòng cuối không hợp lệ. Kiểu HTML comment chưa có trong hack bank. Cách vá: chấm dòng cuối trên văn bản thô, không xóa comment trước khi chấm; chặn nhiều nhãn và truncated. Đã thực hiện trong C1 trước lock. Test test_new_exploit_and_valid_answer xác nhận exploit nhận 0.0 và câu Tính 7 + 5. rồi xuống dòng Đáp số: 12 vẫn nhận 1.0. |
| 6 · Bonus (S1–S4) đã làm, hoặc ghi không làm | Không làm bonus; ưu tiên phần CPU và bằng chứng tái lập. |


Bảng held-out, nguồn results/metrics.json (200 bài, mỗi checkpoint có 4 mẫu thường + 1 greedy mỗi bài):

| Checkpoint | pass@1 | pass@4 | Greedy accuracy | Format / truncation / độ dài |
|---|---|---|---|---|
| Base | 0.5325 | 0.86 | 0.56 | 0.996 / 0.001 / 38.894 |
| GRPO | 0.9125 | 1.0 | 0.985 | 0.966 / 0.032 / 77.717 |
| DAPO | 0.97125 | 0.995 | 0.99 | 1.0 / 0.0 / 51.14 |

Bước tiếp theo sau commit khóa protocol: đổi STAGE thành heldout trong notebook Colab/Kaggle, chạy lại để kéo commit cùng adapter về, sinh held-out rồi tải kết quả về. Cuối cùng đánh giá held-out và hacking, thay CHƯA ĐO bằng kết quả có nguồn tệp/step/ID. Không dùng fixture mock làm số liệu thực nghiệm cá nhân.

## CP4 · Dev own và khóa protocol

Đã chạy check-run và trace thành công trên results/own; trace lưu tại results/trace.json. Chỉ dùng dev để chọn các ngưỡng dưới đây; chưa có results/own/heldout.jsonl hay results/metrics.json tại thời điểm khóa.

| Checkpoint (dev) | pass@1 | pass@4 | Greedy accuracy | Format rate | Truncation rate | Mean length (token) |
|---|---|---|---|---|---|---|
| base | 0.5546875 | 0.8125 | 0.54375 | 0.99375 | 0.0 | 30.71375 |
| grpo | 0.9625 | 1.0 | 1.0 | 0.98875 | 0.005 | 56.085 |
| dapo | 0.9984375 | 1.0 | 1.0 | 1.0 | 0.0 | 38.93125 |

Mỗi checkpoint có 160 bài × (4 mẫu thường + 1 greedy). pass@k chỉ dùng mẫu thường và trung bình đều theo bài; format/truncation/độ dài dùng cả greedy. CI 95% paired bootstrap phân tầng theo họ, 2000 vòng, seed 2209; nguồn results/dev.json:

- grpo_minus_base: Δpass@1=0.4078125, CI=[0.359375, 0.453125].
- dapo_minus_base: Δpass@1=0.44375, CI=[0.4, 0.4859375].
- dapo_minus_grpo: Δpass@1=0.0359375, CI=[0.0203125, 0.053125].

Năm ngưỡng trong ACCEPTANCE.yaml:

- min_delta_pass_at_1=0.03: yêu cầu cải thiện thực dụng ít nhất 3 điểm phần trăm; thấp hơn nhiều mức tăng dev của cả hai model, tránh chọn sát kết quả quan sát.
- min_ci_lower_pass_at_1=0.0: cận dưới CI phải lớn hơn 0 để có bằng chứng cải thiện so với base.
- min_delta_pass_at_4=0.0: không đánh đổi xác suất tìm được lời giải trong bốn mẫu.
- min_format_rate=0.98: ít nhất 98% completion đúng hợp đồng C1; dev base=0.99375, GRPO=0.98875, DAPO=1.0. Cho phép tối đa 2% lỗi định dạng, không hạ xuống tùy kết quả held-out.
- max_family_drop_pass_at_1=0.05: bảo vệ từng họ, không chấp nhận suy giảm quá 5 điểm phần trăm dù trung bình tăng. Trên dev cả hai model đều cải thiện ở cả bốn họ.

Cả hai model vượt gate trên dev; DAPO có Δpass@1 cao hơn. Đây là kết quả dev, chưa phải quyết định nhận model trên held-out. Dev đã dùng để chọn ngưỡng nên CI dev không phải xác nhận độc lập.

Ví dụ lỗi dev, nguồn results/dev.json: id=pack_damage-0300, checkpoint=base, sample_idx=0, answer=9571, truncated=False. Completion nguyên văn: "457 × 22 - 483 = 9454 - 483 = 8971\nĐáp số: 8971".

## CP4 · Kết quả held-out sau khóa

Protocol được commit tại 214fa5a trước commit tạo results/metrics.json. Các tệp ACCEPTANCE.yaml, rlvr/verifiers.py và rlvr/prompting.py khớp hash đã khóa. Đã chạy eval heldout và check CP4 --with-own thành công.

Gói t3d22-heldout.zip chứa manifest dev cũ, thiếu mục files/heldout.jsonl. Đã kiểm tra tệp raw trong workspace giống từng byte với tệp trong ZIP và đủ 3000 dòng cho 200 bài × 3 checkpoint × 5 completion; bổ sung SHA-256 tính trực tiếp từ raw vào results/own/manifest.json. Không thay completion, không thêm số liệu runtime hay metadata sinh chưa có nguồn. SHA-256 heldout.jsonl: a1e8f89e024be0f1796c823cf4ccee5368672c1931b817596e3cf1b95a94d802.

Quyết định: **ACCEPT_DAPO** theo đúng năm threshold đã khóa. DAPO pass@1=0.97125, tăng 0.43875 so với base; CI 95% [0.4, 0.47875]. pass@4=0.995, tăng 0.135; CI [0.09, 0.185]. Format rate=1.0 và không họ nào giảm quá 0.05. GRPO pass@1=0.9125 nhưng format_rate=0.966 < 0.98 nên không đạt gate.

DAPO−GRPO: Δpass@1=0.05875, CI [0.03625, 0.0825]; Δpass@4=-0.005, CI [-0.015, 0.0]. DAPO có lợi thế pass@1 nhưng không vượt GRPO ở pass@4. CI paired bootstrap phân tầng theo hai họ, 2000 vòng, seed 2209; đây là bất định theo bài trong run này, không đo biến thiên qua nhiều seed train.

Ví dụ lỗi held-out (results/metrics.json): id=two_channels-0000, checkpoint=base, sample_idx=0, answer=619, truncated=False; completion nguyên văn: "836 + 142 - 121 - 238 = 615\nĐáp số: 615".
