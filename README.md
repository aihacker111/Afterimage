# wmctta 0.2: RF-DETR + Depth Anything 3 + một world model tự tái cấu trúc

Code đầy đủ luồng của thiết kế **bản 3**. Lúc chạy có ba mô hình:

1. **RF-DETR, đóng băng.** Phát hiện vật (backbone DINOv2).
2. **Depth Anything 3, đóng băng.** Độ sâu theo mét.
3. **Một world model nhỏ, học được.** Dung lượng cố định, lõi chung tự tái cấu trúc.

World model không nhìn ảnh. Nó nhận đầu ra của hai mô hình đóng băng dưới dạng bản đồ BEV và danh sách vật đang theo dõi, rồi đoán ba thứ:
- mỗi vật sẽ đi đâu;
- vật còn ở đó không;
- bản đồ chiếm chỗ của vài bước tới.

Niềm tin của world model được gộp với hộp của RF-DETR. Nhờ vậy vật bị bỏ sót vài khung khi trời xấu vẫn được giữ, và vật bền vững xếp trên các hộp chớp tắt một khung.

**Không có nhãn ở đâu cả, kể cả khi huấn luyện ban đầu.** Đáp án để world model học đến từ khung kế tiếp:
- Depth Anything 3 cho biết bản đồ thật;
- RF-DETR cho biết vật thật sự đi đâu;
- độ sâu cho biết chỗ nào đã trống.

Vì hai mô hình này đóng băng, world model không thể tự sửa đáp án cho dễ.

```
ảnh ─┬─► RF-DETR (đóng băng) ──► hộp ─┐
     └─► Depth Anything 3 (đóng băng) ─► độ sâu ─┴─► hình học + bộ theo dõi (không học)
                                                        │  ▲ vị trí dự đoán cho khung sau
                                         ảnh BEV + token vật + chuyển động xe
                                                        ▼  │
                                   WORLD MODEL: lõi chung (K ô, trạng thái) ─► đầu vật · đầu bản đồ · latent
                                                        │
                          hộp RF-DETR + niềm tin ─► GỘP ─► hộp đầu ra, bản đồ, dự báo
```

## Thư mục

| File | Nội dung |
| --- | --- |
| `wmctta/config.py` | Toàn bộ tham số và ba bộ cấu hình: `paper`, `cpu_demo`, `test`. |
| `wmctta/experts.py` | Lớp bọc RF-DETR và Depth Anything 3; hai chuyên gia **giả lập** cho thế giới giả lập. |
| `wmctta/geometry.py` | Hình học không học: chiếu ngược độ sâu, lọc điểm bay, bản đồ chiếm chỗ, SE(2), dời bản đồ và điểm giữa các khung. |
| `wmctta/tracker.py` | Đưa hộp lên BEV, chiếu ngược ra ảnh, bộ theo dõi (ghép Hungarian, sinh, giữ, xóa), luật gộp, ảnh BEV đầu vào. |
| `wmctta/core/` | Lõi chung: 6 toán tử đọc trọng số từ một dải tham số cố định của mỗi ô, bộ gen, mặt nạ token, ước lượng FLOP. |
| `wmctta/heads.py` | Bộ mã hóa ảnh BEV và token vật; đầu vật, đầu bản đồ, đầu latent. |
| `wmctta/world_model.py` | Ghép các phần, chia nhóm tham số, báo cáo ngân sách, checkpoint. |
| `wmctta/learners.py` | Đường học: đáp án từ chuyên gia ở t+1, đáp án trễ cho tầm h, ôn ký ức; 5 phương pháp. |
| `wmctta/evolution.py` | Tiến hóa bóng: chấm theo cặp, δ, cận dưới tin cậy, rào chắn, cấu trúc cũ chạy bóng để quay lại. |
| `wmctta/guards.py` | Rào chắn: không tệ hơn bản gốc trên các khung gần nhất, chống sụp, ngân sách cứng, khôi phục. |
| `wmctta/memory.py` | Ký ức sự kiện (lúc chạy) / bộ nhớ ôn lại (huấn luyện ban đầu). |
| `wmctta/agent.py` | Đường nóng và đường học (đồng bộ, hoặc chạy nền trong một luồng riêng). |
| `wmctta/pretrain.py` | Huấn luyện ban đầu bằng đúng đường học lúc chạy, không nhãn. |
| `wmctta/metrics.py`, `run.py` | mAP kiểu COCO của hộp đầu ra và của RF-DETR đứng một mình; IoU dự báo bản đồ với mốc "thế giới đứng yên". |
| `wmctta/data/` | Thế giới giả lập với thời tiết đổi liên tục; bộ đọc SHIFT. |
| `wmctta/viz/` | Xem hệ thống học theo thời gian thực: `telemetry.py` (gói mỗi khung thành JSON), `server.py` (máy chủ web nhỏ, luồng SSE, nút dừng/chạy), `viewer.html` (trang xem). |
| `scripts/` | `download.py` (SHIFT + trọng số), `pretrain.py`, `run_online.py`, `live.py` (xem trực tiếp), `finetune_rfdetr.py` (RF-DETR trên SHIFT clear/daytime), `compare.py`, `check_shift_poses.py`. |
| `tests/` | 58 bài kiểm thử (4 bài chỉ chạy khi có GPU). |

## Ngân sách world model (bộ cấu hình `paper`)

| Phần | Tham số | Lúc chạy |
| --- | --- | --- |
| Mã hóa ảnh BEV (100×100 ô → 25×25 token) | 0,17M | Giữ nguyên |
| Mã hóa token vật (tối đa 64 vật) | 0,07M | Giữ nguyên |
| Lõi chung (8 ô × 230k, cộng hạ tầng) | **2,00M, đúng con số này mãi mãi** | Học và tái cấu trúc |
| Đầu vật | 0,07M | Học |
| Đầu bản đồ | 0,34M | Học |
| Đầu latent | 0,28M | Học |
| **Tổng** | **2,93M** | 2,69M được cập nhật lúc chạy |

Lõi chung tốn ~3,3 GFLOP mỗi khung với 689 token.

Số vật thay đổi theo từng khung, nhưng token vật được đệm đến 64 và che bằng mặt nạ. Mô hình không bao giờ lớn lên, và vật đệm không ảnh hưởng gì; có bài kiểm thử riêng cho điều này.

## Mỗi khung hình

**Đường nóng.**

1. Dời các vật đang theo dõi sang hệ tọa độ mới bằng chuyển động xe.
2. RF-DETR cho hộp (giữ cả hộp điểm thấp, từ 0,05); Depth Anything 3 cho độ sâu.
3. Từ độ sâu dựng bản đồ chiếm chỗ. Mỗi hộp được đặt lên BEV bằng phân vị 30% độ sâu trong hộp.
4. Bộ theo dõi ghép hộp với vật, dùng vị trí mà world model đoán ở khung trước. Cổng ghép là 3 m + 5% khoảng cách, và lớp vật phải khớp.
5. Gộp:
   - Hộp khớp với vật đã có từ 2 lần gặp trở lên được nâng điểm: `s' = 1 − (1 − s)(1 − 0,5·p_còn)`.
   - Vật bị bỏ sót vẫn có hộp, chiếu từ vị trí dự đoán, nếu `p_còn·0,85^(khung bỏ sót − 1) ≥ 0,3` và độ sâu không thấy ô đó trống.
   - Điểm của hộp đó là xác suất ấy nhân với điểm trung bình mà vật từng có.
   - Không bao giờ bỏ hộp mà RF-DETR đã thấy.
6. World model chạy trên khung t và cho:
   - dịch chuyển của từng vật ở t+1…t+H;
   - xác suất vật còn ở t+1;
   - bản đồ t+1…t+H.

**Đường học, khi khung t+1 đến.** Đường học học về khung t; với tầm h, nó học về khung t+1−h.

1. Lấy đáp án:
   - **bản đồ:** bản đồ quan sát ở t+1, dời về hệ tọa độ của khung nguồn;
   - **chuyển động:** vị trí ở t+1 của vật được RF-DETR thấy lại với điểm ≥ 0,5, đổi về hệ tọa độ của khung nguồn;
   - **tồn tại:** 1 nếu vật được thấy lại tự tin; 0 nếu ô dự đoán của nó trống theo độ sâu; còn lại thì bỏ qua;
   - **latent:** latent ở t+1 lấy từ bản sao EMA.
2. Loss gồm BCE bản đồ, smooth-L1 chuyển động, BCE tồn tại, smooth-L1 latent và hệ số phương sai chống sụp. Mẫu ôn từ ký ức được trộn thêm.
3. Chỉ lõi chung và các đầu được cập nhật. Hai chuyên gia và hai bộ mã hóa đầu vào không đổi.
4. Tiến hóa bóng và rào chắn chạy như ở bản 2.
   - Rào chắn so world model đang chạy với bản gốc trên vài khung gần nhất, cùng đáp án từ chuyên gia.
   - Tệ hơn quá 10% thì tạm dừng và giảm tốc độ học. Hỏng 3 lần liên tiếp thì nạp lại bản gốc.

**Huấn luyện ban đầu** dùng đúng đường học này, chỉ khác ba điểm:
- học mọi tham số;
- tốc độ học cao hơn, theo lịch cosine;
- mọi khung đều vào bộ nhớ ôn lại.

Không có nhãn. Đây là bài học từ bản 2: đáp án lúc huấn luyện ban đầu phải cùng kiểu với đáp án lúc chạy.

## Kết quả chạy thử (thế giới giả lập, chuyên gia giả lập, CPU)

Thiết lập:
- Bộ cấu hình `cpu_demo`: world model 0,69M tham số.
- Huấn luyện ban đầu 4.000 khung trời quang, không nhãn, mất khoảng 20 phút.
- Luồng 1.300 khung: quang 150 → hoàng hôn 250 → đêm 300 → sương mù 300 → mưa 300.
- Chỉ số tính trên cả luồng. Checkpoint và kết quả nằm trong `runs/`.

| Phương pháp | mAP đầu ra | AP50 | IoU dự báo bản đồ t+1 | IoU dự báo t+3 | Đường nóng | Đường học |
| --- | --- | --- | --- | --- | --- | --- |
| `raw` (RF-DETR giả lập một mình) | 28,5 | 36,2 | 13,7 (= đứng yên) | 4,7 | 2 ms | – |
| `cv` | 28,6 | 36,6 | 13,7 | 4,7 | 3 ms | – |
| `frozen` | **29,8** | 38,6 | 18,8 | 9,1 | 17 ms | – |
| `fixed` | **29,8** | 38,8 | **22,0** | 10,0 | 19 ms | 180 ms |
| `ours` | 29,7 | 38,6 | 21,1 | **10,2** | 19 ms | 231 ms |

**Đọc kết quả.**

1. **World model làm hộp tốt hơn khi trời xấu.** Gộp với world model nâng mAP thêm 1,3 điểm so với detector đứng một mình. Ở cửa sổ đầu ban đêm, mAP tăng từ 29,6 lên 35,1. Theo dõi với vận tốc không đổi gần như không giúp (+0,1), nên phần lợi đến từ chuyển động và niềm tin tồn tại mà world model đã học, không đến từ việc theo dõi.
2. **Học lúc chạy giúp dự báo bản đồ.** IoU ở t+1 tăng từ 18,8 (đóng băng) lên 22,0, trong khi mốc "thế giới đứng yên" là 13,7. Với hộp vật thì học lúc chạy chưa thêm được gì so với bản đóng băng.
3. **Rào chắn hoạt động.** Trong sương mù, world model đang học tệ hơn bản gốc 13–59% trên các khung gần nhất. Hệ thống tạm dừng học 2 lần rồi nạp lại bản gốc.
4. **Tiến hóa chạy đủ vòng.** Trong 19 biến thể, 1 biến thể đổi mặt nạ được nhận (+6,5%). Cấu trúc cũ chạy bóng sau đó không thắng (+1,0% < δ), nên không quay lại. Lần nạp lại bản gốc ở bước 1050 trả cấu trúc về ban đầu. Tổng lại `ours` không hơn `fixed` trên luồng này.

**Đây vẫn là thế giới giả lập với chuyên gia giả lập.** Bảng trên kiểm tra rằng luồng và thuật toán làm đúng việc của chúng; nó chưa phải bằng chứng trên dữ liệu thật.

## Phương pháp so sánh

Mọi phương pháp dùng cùng hai chuyên gia và cùng bộ đánh giá.

| Tên | Nội dung | Đo được gì |
| --- | --- | --- |
| `raw` | RF-DETR đứng một mình | mốc gốc |
| `cv` | bộ theo dõi + gộp, chuyển động vận tốc không đổi, p_còn = 0,6 cố định | phần đóng góp của theo dõi và gộp |
| `frozen` | world model sau huấn luyện ban đầu, không học lúc chạy | phần đóng góp của world model đã học |
| `fixed` | học lúc chạy, tắt tái cấu trúc | phần đóng góp của thích nghi |
| `ours` | học lúc chạy + tiến hóa bóng | phần đóng góp của tiến hóa |

## Chạy

```bash
pip install torch numpy scipy pillow pytest
python -m pytest -q

# Thế giới giả lập với chuyên gia giả lập (CPU, không tải gì)
python scripts/pretrain.py --preset cpu_demo --data synthetic --out runs/src
python scripts/run_online.py --ckpt runs/src/world_model.pt --methods raw cv frozen fixed ours \
    --schedule clear:150 dusk:250 night:300 fog:300 rain:300 --out runs/online

# SHIFT với RF-DETR và Depth Anything 3 (GPU)
pip install rfdetr huggingface_hub opencv-python ijson   # và Depth Anything 3 từ github.com/ByteDance-Seed/Depth-Anything-3
python scripts/download.py all --root data         # SHIFT (bản sao trên Hugging Face) + trọng số, ghi data/downloads.json
python scripts/check_shift_poses.py --ann data/shift/discrete/videos/train/front/ann_index \
    --img-root data/shift/discrete/videos/train/front/videos
python scripts/pretrain.py --preset paper --data shift --shift-dir data/shift/discrete/videos/train/front \
    --downloads data/downloads.json --out runs/src_shift --set 'device="cuda"'
python scripts/run_online.py --ckpt runs/src_shift/world_model.pt --data shift \
    --shift-dir data/shift/discrete/videos/val/front --downloads data/downloads.json \
    --per-domain 3 --out runs/shift --set 'device="cuda"'
```

**Dữ liệu SHIFT: máy chủ gốc đã ngừng.** `dl.cv.ethz.ch` không còn phân giải được từ các DNS công cộng (shift-dev issue #80), nên `download.py` mặc định lấy bản sao cộng đồng trên Hugging Face (`KevinConnorLee/SHIFT`).

Bản sao này có `discrete/videos/{train,val}/front`, gồm `img.tar` (video MP4), `det_2d.json` và `seq.csv`. Hai phần nó **không có**:
- **`continuous/`** (thời tiết đổi liên tục trong một chuỗi). Thay vào đó, `run_online.py` ghép các chuỗi rời của `val` thành một luồng liên tục theo thứ tự ban ngày → chạng vạng → đêm, và trong mỗi khoảng là quang → mây → u ám → mưa → sương. `--per-domain` chọn số chuỗi cho mỗi kiểu.
- **Độ sâu theo từng split.** Không chấm được dự báo bản đồ bằng độ sâu thật của SHIFT; mAP vẫn chấm bình thường.

**`download.py` làm ba việc:**
1. **Tải** `img.tar` (train ~60 GB, val ~10 GB), `det_2d.json` và `seq.csv`.
2. **Lập chỉ mục** `det_2d.json` theo từng chuỗi vào `ann_index/`. File nhãn của train nặng ~3 GB; cài `ijson` để đọc dạng luồng, không phải nạp cả file vào RAM.
3. **Chép video MP4 ra `videos/`**, không giải mã thành ảnh. Ảnh được giải mã ngay lúc đọc, nên không tốn hàng trăm GB ổ đĩa. Với train, chỉ chép các chuỗi trời quang, ban ngày (`--select`).

Sau bước 3 có thể xóa `img.tar` để lấy lại chỗ.

Nếu máy chủ gốc hoạt động lại: `--source ethz`, hoặc `--base-url <địa chỉ mới>`.

Tải SHIFT nghĩa là bạn chấp nhận giấy phép CC BY-NC-SA 4.0 của bộ dữ liệu.

- Nhãn và độ sâu thật của SHIFT chỉ dùng để chấm: `--depth-root` chỉ phục vụ việc đánh giá dự báo bản đồ.
- `--set section.key=value` ghi đè mọi tham số, ví dụ `'online.sync=false'` để chạy đường học nền, hoặc `'online.horizons=[1,2,3]'` để học thêm các tầm dài.

## Fine-tune RF-DETR trên miền nguồn của SHIFT

RF-DETR gốc học trên COCO (ảnh thật), nên trên ảnh giả lập của SHIFT nó nhận nhầm khá nhiều ngay cả khi trời đẹp. Ta fine-tune nó **chỉ trên clear/daytime của split train**: detector học hình dạng vật trong SHIFT, còn mọi thời tiết khác vẫn chưa từng thấy cho tới lúc chạy, đúng bài toán Afterimage giải. Valid/test lấy từ các chuỗi train được giữ riêng; split val (dùng cho luồng thời tiết thay đổi) không bị đụng tới.

```bash
pip install -U "rfdetr[train]"
# 1. Xuất dữ liệu COCO: mỗi 10 khung lấy 1, ảnh đúng kích thước detector nhận lúc chạy
python scripts/finetune_rfdetr.py prepare --shift-dir data/shift/discrete/videos/train/front --out data/shift_coco
# 2. Fine-tune từ trọng số COCO; checkpoint tốt nhất được ghi vào data/downloads.json
python scripts/finetune_rfdetr.py train --data data/shift_coco --out runs/rfdetr_shift --downloads data/downloads.json
# Quay lại RF-DETR COCO để so sánh
python scripts/finetune_rfdetr.py use-coco --downloads data/downloads.json
```

Sau bước 2, `pretrain.py`, `run_online.py`, `live.py` tự dùng detector mới (qua `--downloads`). Nên pretrain lại world model với detector mới.

## Xem trực tiếp lúc hệ thống học

`scripts/live.py` chạy đúng vòng lặp của `run_online.py` (phương pháp `ours`, có học và tiến hóa) và mở một trang web cập nhật từng khung:

- **Camera:** hộp RF-DETR (xanh dương mảnh), hộp đầu ra sau khi gộp (xanh lá), hộp được world model giữ lại khi RF-DETR bỏ sót (cam), nhãn thật nét đứt (chỉ để xem, không đi vào việc học).
- **Bản đồ BEV:** chiếm chỗ/trống từ độ sâu, dự báo t+1 (tím), các vật đang theo dõi với đường đi dự đoán.
- **Bộ não:** 8 ô của lõi chung với toán tử, nguồn đọc và mặt nạ hiện tại; các biến thể đang chạy bóng, tiến độ và mức lợi; số lần nhận / loại / quay lại.
- **Nhịp học:** các thành phần loss, độ bất ngờ, mAP theo cửa sổ 100 khung (RF-DETR so với đầu ra), số vật giữ lại đúng, trạng thái rào chắn, nhật ký sự kiện.

```bash
# Trên máy chủ GPU
python scripts/live.py --ckpt runs/src_shift/world_model.pt --data shift \
    --shift-dir data/shift/discrete/videos/val/front --downloads data/downloads.json \
    --per-domain 3 --set 'device="cuda"' --record runs/live/replay.jsonl

# Trên máy của bạn: mở đường hầm SSH, rồi vào http://localhost:8000
ssh -N -L 8000:localhost:8000 hung@<địa chỉ máy chủ>

# Không có GPU: thế giới giả lập, chạy ngay trên CPU
python scripts/live.py --ckpt runs/src/world_model.pt
```

- Nút trên trang: tạm dừng / chạy tiếp, chạy từng khung, chỉnh số khung mỗi giây (`--fps 0` = nhanh nhất có thể).
- Máy chủ chỉ nghe ở `127.0.0.1`. `--host 0.0.0.0` mở trang cho cả mạng nội bộ, **không có mật khẩu**.
- `--record file.jsonl` ghi mọi khung. Đặt file đó cạnh `viewer.html` dưới tên `replay.jsonl`, trang sẽ tự chuyển sang chế độ phát lại (có thanh tua), dùng được trên bất kỳ máy chủ web tĩnh nào, ví dụ `python -m http.server`.
- Ảnh gửi lên trang được thu nhỏ (`--img-width 384`); `--bev-step 2` và `--jpeg-quality 55` làm bản ghi nhẹ hơn.

## Giới hạn

- **Lớp bọc RF-DETR và Depth Anything 3, và `download.py`, viết theo tài liệu và mã nguồn của các dự án đó, chưa chạy với mạng thật** (máy này không tới được máy chủ của SHIFT và Hugging Face). Phần giải nén video và đọc thư mục đã được kiểm thử trên dữ liệu giả. Hai điểm cần kiểm khi chạy lần đầu:
  - **Tên lớp của RF-DETR:** code lấy tên lớp từ `class_name` nếu có, nếu không thì tra `COCO_CLASSES`. README không nói rõ `class_id` đếm từ 0 hay từ 1.
  - **Depth Anything 3:** README dùng đường dẫn ảnh cho `inference`, nên code thử truyền mảng ảnh trước rồi mới đến tệp tạm. Với bản metric, mét được tính bằng `focal · output / 300`.
- **Chuyên gia giả lập chỉ để kiểm thử luồng.** Chúng dựa trên đáp án của trình vẽ: bỏ sót theo khoảng cách, kích thước và tầm nhìn, có hộp sai chớp tắt, và độ sâu có nhiễu, có lệch. Kết luận thật cần RF-DETR và Depth Anything 3 trên SHIFT.
- **World model không làm RF-DETR tự giỏi lên.** Vật mà RF-DETR chưa từng thấy thì không cứu được. Tent hoặc CoTTA áp lên RF-DETR là hướng bổ sung.
- **Bản đồ BEV 2D** dùng xấp xỉ khoét theo tia. Hộp chiếu ngược giả định vật đứng trên mặt phẳng đất, camera không nghiêng.
- **Quy ước `extrinsics` của SHIFT** được đọc là camera→thế giới, góc Euler XYZ. Chạy `check_shift_poses.py` trước khi tin vào chuyển động xe.
