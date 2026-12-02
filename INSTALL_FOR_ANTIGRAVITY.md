# Hướng Dẫn Cài Đặt Hệ Thống NFL AI V7.8 Bằng Antigravity Trên Máy Mới (`DESKTOP-4FEPAEL`)

> **[CẢNH BÁO BẢO MẬT QUAN TRỌNG]**
> Gói cài đặt này có chứa file `.env` thật kèm `GEMINI_API_KEY` / `GEMINI_API_KEYS` (theo yêu cầu truyền nội bộ qua USB/LAN).
> **Tuyệt đối không** chia sẻ file ZIP này lên mạng công cộng, Google Drive công khai hoặc kho Git. Nếu cần chia sẻ chỉ mã nguồn, hãy xóa `.env` và dùng `.env.example`.

---

## 1. Giải Nén Đúng Vị Trí (Bắt Buộc Trên Ổ `D:\`)

1. Giải nén file `NFL_AI_Full_Offline_Bundle_v78.zip` trực tiếp vào ổ **`D:\`** (trên `DESKTOP-4FEPAEL` là ổ HDD **932 GB**, giúp giữ sạch ổ SSD `C:\` 233 GB).
2. Kiểm tra đường dẫn sau khi giải nén **PHẢI là**:
   - `D:\NFL AI\`
   - Trong đó có sẵn `D:\NFL AI\run_nfl_video_producer.py`, `D:\NFL AI\tools\bootstrap_target_pc.py`, `D:\NFL AI\assets\`, `D:\NFL AI\vendor_pkgs\`, `D:\NFL AI\tools\blender\`.
   - **Tránh lỗi lồng thư mục**: Không để thành `D:\NFL AI\NFL AI\...`.

---

## 2. Prompt Mẫu Copy-Paste Cho Antigravity Trên Máy Đích

Mở thư mục **`D:\NFL AI`** trong **Antigravity** trên máy mới, sau đó dán nguyên văn đoạn lệnh sau cho Antigravity:

```text
Hãy đọc file D:\NFL AI\INSTALL_FOR_ANTIGRAVITY.md và cài đặt toàn bộ hệ thống NFL AI V7.8 lên máy này.
Lưu ý phần cứng máy này là Xeon E3-1230 v5, 32 GB RAM, GTX 750 Ti (2 GB, sm_50), ổ D:\ trống nhiều, ổ C:\ cần giữ 0 byte rác.
Hãy chạy trước --dry-run, sau đó chạy python "D:\NFL AI\tools\bootstrap_target_pc.py" --install-all --force-cpu-torch, kiểm tra lại plugin, MCP, unit tests và báo cáo kết quả cho tôi.
```

---

## 3. Điều Kiện Tiên Quyết Trên Windows (Nếu Máy Đích Chưa Có)

Trước khi chạy `bootstrap_target_pc.py`, Antigravity (hoặc người dùng) cần đảm bảo các công cụ sau đã có trên `PATH`:

| Công cụ | Yêu cầu | Ghi chú tương thích |
|---|---|---|
| **Python** | **3.12 (x64)** *(khuyến nghị đúng 3.12)* | `vendor_pkgs/` đóng gói sẵn chứa các thư viện C-extension `.cp312-win_amd64.pyd`. Nếu máy đích dùng Python 3.11 hoặc 3.13, chạy lại `python tools/install_sports_arsenal.py` để biên dịch/tải lại đúng phiên bản Python. |
| **Node.js LTS** | **v20+** *(đã kiểm thử trên v24.19.0)* | Cần `npm.cmd` để phục hồi `remotion_studio/node_modules`. |
| **FFmpeg & FFprobe** | Bản đầy đủ (`ffmpeg`, `ffprobe` trên `PATH`) | Dùng cho VideoComposer, AudioStitching và QC. |
| **Google Chrome** | `C:\Program Files\Google\Chrome\Application\chrome.exe` | Dùng cho Remotion headless render & 4K Chrome Vector RGBA HUD. |

---

## 4. Quy Trình Cài Đặt Từng Bước (Dành Cho Antigravity)

> Luôn ghim `TEMP` và `TMP` vào `D:\NFL AI\cache\temp` trước khi chạy bất kỳ lệnh Python/Node nào; trên PowerShell dùng `npm.cmd` (không gọi `npm` trần để tránh lỗi ExecutionPolicy trên `npm.ps1`).

### Bước 1: Kiểm tra phần cứng & kế hoạch cài đặt (`--dry-run`)
```powershell
$env:TEMP="D:\NFL AI\cache\temp"; $env:TMP="D:\NFL AI\cache\temp"
python "D:\NFL AI\tools\bootstrap_target_pc.py" --dry-run
```

### Bước 2: Chạy cài đặt tự động toàn phần (`--install-all`)
Trên `DESKTOP-4FEPAEL` (GTX 750 Ti 2 GB `sm_50`), script tự động chọn PyTorch **CPU-only** (hoặc ép tường minh bằng `--force-cpu-torch`):
```powershell
$env:TEMP="D:\NFL AI\cache\temp"; $env:TMP="D:\NFL AI\cache\temp"
python "D:\NFL AI\tools\bootstrap_target_pc.py" --install-all --force-cpu-torch
```

Script `bootstrap_target_pc.py` tự động thực hiện 5 tác vụ:
1. Tạo đầy đủ cấu trúc `cache/` trên `D:\NFL AI` và khóa `0 bytes` ghi ra `C:\`.
2. Cài đặt Antigravity Plugin `nfl-broadcast-engine` vào `~/.gemini/config/plugins/nfl-broadcast-engine`, cài `AGENTS.md` vào `~/.gemini/config/rules/` (nếu máy đích đã có file `AGENTS.md` khác thì tự động lưu song song thành `AGENTS_nfl_pure_gemini.md`, không ghi đè), cập nhật `.agents/mcp_config.json` theo đường dẫn `python.exe` của máy mới, và merge an toàn `colab-mcp` / `chrome-devtools` vào `~/.gemini/config/mcp_config.json`.
3. Cài đặt `requirements_core.txt` và PyTorch CPU-only (`https://download.pytorch.org/whl/cpu`), tránh xung đột wheel `cu130` (`sm_75+`) trên GTX 750 Ti.
4. Khôi phục `remotion_studio/node_modules` bằng `npm.cmd ci` (cache ghim vào `D:\NFL AI\cache\npm`).
5. Xác minh `.env`, chạy `tools/install_sports_arsenal.py --verify`, `unittest`, và `.agents/scripts/stop_cache_guard.py`.

### Bước 3: Tải lại Plugin & MCP trong Antigravity
Sau khi `bootstrap_target_pc.py` hoàn tất với mã thoát `0`, reload cửa sổ Antigravity (hoặc mở lại workspace `D:\NFL AI`) để Antigravity nhận plugin `nfl-broadcast-engine`, rules, hooks và `nfl-blender-mcp`.

*(Nếu muốn bật automation chạy ngầm ban đêm, sao chép `antigravity_bundle/sidecars/nightly_nfl_automation.sidecar.json` vào `~/.gemini/config/sidecars/nightly-nfl-automation/sidecar.json`.)*

---

## 5. Hồ Sơ Vận Hành Riêng Cho `DESKTOP-4FEPAEL` (Xeon E3-1230 v5 / 32 GB RAM / GTX 750 Ti 2 GB)

### Những phần KHÔNG được chạy GPU local
- **GTX 750 Ti (2 GB, Maxwell `sm_50`)** không tương thích PyTorch CUDA hiện đại (`sm_75+`), không có nhân OptiX cho Blender 4.2 Cycles, và không dùng được NVENC VBR đời mới ổn định.
- **Khắc phục:** Luôn dùng PyTorch CPU-only ở máy local, xuất phim với `--cpu --workers 2`, và đẩy các công đoạn nặng GPU lên Google Colab (T4/L4) qua `colab_offload_pack.py`.

### Dữ liệu GPU đã được tính sẵn trong gói Offline (`cache/`)
Nhờ được đóng gói sẵn từ máy nguồn, `DESKTOP-4FEPAEL` **có thể dùng ngay** mà không cần chạy lại GPU nặng:
- `cache/player_tracks/` (`beat2_foot_tracks.json` + ảnh kiểm chứng foot-halo)
- `cache/rife_slowmo/` (3 clip slow-mo 0.55x đã nội suy sẵn)
- `cache/remotion_plates/` (6 motion plates 3D 1080p)
- `cache/remotion_draft/` (manifest & dữ liệu Draft Gate)
- `cache/tts/` (199 file `.mp3` giọng đọc Gemini `vi-VN` + `word_timestamps_align.json`)
- `cache/smart_cuts/`, `cache/nflverse/`, `cache/audio/`, `cache/storyline_v8/`, `cache/postprod_sync/`

### Các lệnh vận hành khuyến nghị trên `DESKTOP-4FEPAEL`
1. **Chạy kiểm thử hệ thống:**
   ```powershell
   $env:TEMP="D:\NFL AI\test_tmp"; $env:TMP="D:\NFL AI\test_tmp"
   python -m unittest discover -s tests -p "test_*.py"
   ```
2. **Dựng/cập nhật CapCut 4-Pane Draft Preview (khóa Draft Gate trước khi render):**
   ```powershell
   $env:TEMP="D:\NFL AI\cache\temp"; $env:TMP="D:\NFL AI\cache\temp"
   python "D:\NFL AI\tools\build_remotion_draft_preview.py" --html-only
   ```
3. **Render Master Video 1 giờ bằng CPU (sau khi người dùng duyệt Draft):**
   ```powershell
   $env:TEMP="D:\NFL AI\cache\temp"; $env:TMP="D:\NFL AI\cache\temp"
   python "D:\NFL AI\run_nfl_video_producer.py" --full --cpu --workers 2
   ```
4. **Đẩy tác vụ GPU nặng (quét 3 giờ footage / CV / Blender) lên Google Colab T4/L4:**
   ```powershell
   $env:TEMP="D:\NFL AI\cache\temp"; $env:TMP="D:\NFL AI\cache\temp"
   python "D:\NFL AI\tools\colab_offload_pack.py" --v6-pack --episode-slug super_bowl_li --game-id 2016_21_NE_ATL --gpu-tier L4
   ```
