# Phản tư Day 22

## 1 · Zero-std và gradient

Với p̂=0.95, G=8, p^8+(1-p)^8=0.6634204313281248 (66.34%). Nếu mọi tổng reward trong nhóm bằng nhau, group advantage bằng 0 nên gradient của surrogate nhóm bằng 0 khi beta=0, không có KL penalty. Correctness giống nhau chưa đủ nếu format/phạt độ dài khác nhau.

Run thật: GRPO có 66/120 nhóm sinh mới đồng reward (0.55); DAPO 227/282 (0.804965), theo rewards trong results/own/*_rollouts.jsonl. Log step 59 của DAPO có zero-std=1.0, correctness=1.0, loss=0, grad_norm=0. Đây không phải cùng điều kiện p̂=0.95 cố định: policy và phân phối prompt thay đổi, DAPO sinh lại theo tín hiệu. Calibration base dự đoán 0.422746/0.027722 cho GRPO/DAPO; không dùng dự đoán đó như số đo policy cuối.

## 2 · Format hay tính đúng hơn?

Nguồn results/own/heldout.jsonl, verifier đã khóa. Chỉ dùng 800 mẫu thường mỗi checkpoint để phù hợp pass@1; P(đúng khi đạt C1) = số vừa correct vừa formatted / số formatted. Truncated vẫn correctness=0. Kết quả:

- base: 426/796=0.535176
- grpo: 730/766=0.953003
- dapo: 777/800=0.971250

Base→GRPO cải thiện accuracy có điều kiện dù format trên toàn bộ dòng giảm 0.996→0.966; DAPO format=1.0 và accuracy có điều kiện=0.97125. Vì vậy kết quả không chỉ do format, có cải thiện correctness. Tuy nhiên không suy ra thành phần train nào gây cải thiện khi nhiều thành phần đổi đồng thời. Số đếm gồm greedy cũng lưu riêng trong submission/analysis.json, không trộn mẫu số với bảng trên.

## 3 · pass@1, pass@4 và entropy

pass@1 đo xác suất một mẫu đúng; pass@4 đo ít nhất một trong bốn mẫu đúng. Ví dụ lý thuyết n=4 trên hai bài: A có c=[4,0] cho pass@1=0.5, pass@4=0.5; B có c=[1,1] cho pass@1=0.25, pass@4=1.0. Phân bổ lỗi giữa bài và tính đa dạng tạo thứ hạng khác nhau.

Run held-out: DAPO pass@1=0.97125>GRPO 0.9125, nhưng pass@4=0.995<GRPO 1.0 (results/metrics.json). Entropy train step 60 DAPO=0.004083, GRPO=0.184791 (results/own/*_log.jsonl). Đó là quan sát ở các phân phối train khác nhau, không phải phép đo entropy trên held-out hoặc bằng chứng entropy gây đổi thứ hạng.

## 4 · CI, sai số chuẩn và cỡ mẫu

DAPO−GRPO held-out Δpass@1=0.05875, CI 95% [0.03625,0.0825] không chứa 0; Δpass@4=-0.005, CI [-0.015,0.0] có 0 ở biên (results/metrics.json). Bootstrap paired theo ID, phân tầng họ, 2000 vòng, seed 2209.

Với một accuracy Bernoulli độc lập trên 200 bài, SE=sqrt(p(1-p)/200), tối đa 0.03536; nửa độ rộng CI chuẩn 95% tối đa 0.0693. Muốn nửa độ rộng 0.03 cho một tỷ lệ cần ceil(1.96^2*0.25/0.03^2)=1068 bài, giả định xấp xỉ chuẩn. Đây là bài toán độ chính xác, khác yêu cầu power phát hiện chênh lệch.

Trên 200 delta pass@1 paired của run này, SD=0.175399, SE≈0.012403 (submission/analysis.json). Với SD cố định, n≈(1.96*SD/0.03)^2 cho độ rộng; để power khoảng 80% phát hiện delta 0.03 với kiểm định hai phía 5%, n≈((1.96+0.84)*SD/0.03)^2. Những công thức này giả định bài độc lập và phân phối tương lai tương tự; nhiều completion cùng bài không phải nhiều bài độc lập. Để thiết kế thí nghiệm tiếp, ước lượng SD trên dev hoặc pilot mới, không dùng held-out này để điều chỉnh quyết định đã khóa.

## 5 · Giới hạn kết luận và đối chứng

Chỉ kết luận về cả pipeline. GRPO và DAPO đổi đồng thời dữ liệu, loss, clip, mask, reward và sampling; chưa tách được nguyên nhân. Trong run này ratio clip mean đo được bằng 0 tại các step báo cáo, nên không thể khẳng định Clip-Higher đã trực tiếp tạo mức tăng.

Đối chứng tiếp trên dev: giữ cùng 240 ID, seed, model/revision, prompt/decode, ngân sách và các cấu hình khác; chỉ đổi epsilon_high từ 0.2 sang 0.28. Lặp nhiều seed, so paired pass@1, ratio clip, entropy; sau đó thử riêng loss, mask, penalty và sampling. Chưa thực hiện các đối chứng này; cần protocol/held-out mới nếu tiếp tục xác nhận.

## 6 · Báo động khi train bằng verifier yếu

Theo dõi chênh lệch weak−strict trên cùng completion, FPR ngân hàng negative, format và lỗi cụ thể. results/hacking.json cho weak FPR=25/40=62.5%, strict=0/40=0%. Inflation DAPO held-out bằng 0 ở cả hai họ, nhưng không chứng minh weak an toàn hoặc train bằng weak sẽ có kết quả tương tự: run hiện tại train bằng C1.

Reward tăng có thể do format, metadata hoặc độ dài. Ở step 1→59 DAPO, correctness tăng 0.65625→1.0, format giữ 0.1 và penalty giữ 0.0; riêng hai step này reward tăng gắn với correctness. Cần chấm độc lập bằng C1 và theo dõi generalization, không chỉ reward train.

## 7 · Chọn RLVR, SFT hay DPO

RLVR phù hợp số học tồn kho hoặc code có unit test khi có verifier đáng tin: tín hiệu là reward tính lại được, cần audit false positive. SFT phù hợp có cặp đầu vào–lời giải mẫu chất lượng như định dạng hóa báo cáo: tín hiệu là output chuẩn. DPO phù hợp chất lượng khó chấm bằng luật, như độ rõ ràng khi viết: tín hiệu là cặp câu trả lời ưu tiên/kém ưu tiên cùng prompt do người đánh giá cung cấp. Chọn theo độ tin cậy và chi phí thu tín hiệu, không chỉ theo thuật toán.

## Khai báo AI

Có dùng OpenAI Codex để đọc đặc tả, triển khai code CP1–CP5, đề xuất/viết test hồi quy, chạy kiểm tra, phân tích raw/log, soạn báo cáo và phản tư, quản lý commit/push theo yêu cầu. Kết quả GPU được lấy từ run thực đã tải về và manifest/log, không tạo completion hay số đo giả. Run train lại được sao lưu riêng; bộ nộp dùng run đã khóa tại 214fa5a và đánh giá tại 36f1374. Kiểm lại bằng test công khai, trace, hash frozen, protocol/commit order, evaluation và submit-check. Người nộp cần tự đọc, hiểu, xác nhận nội dung và tự nộp link LMS; đây là bản giải thích kỹ thuật có AI hỗ trợ, không phải lời kể trải nghiệm cá nhân do AI suy đoán.
