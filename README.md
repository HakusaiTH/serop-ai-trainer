<p align="center"><img src="assets/logo.webp" width="280" alt="SEROP"></p>

# SEROP AI Trainer

เทรนโมเดล AI สำหรับ **SEROP ESP-AI** (ESP32-S3 CAM) ใน Google Colab — **cell เดียว** ติดตั้งทุกอย่างแล้วเปิดหน้าต่าง GUI ให้ใช้ได้ทันที ไม่ต้องแก้โค้ด

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HakusaiTH/serop-ai-trainer/blob/main/SEROP_AI_Trainer.ipynb)

## วิธีใช้

1. กดปุ่ม **Open in Colab** ด้านบน (โน้ตบุ๊กตั้งให้ใช้ **T4 GPU** อยู่แล้ว — ถ้าไม่ใช่: Runtime → Change runtime type → T4 GPU)
2. กด ▶ ที่ cell เดียวของโน้ตบุ๊ก → รอติดตั้ง ~3–5 นาที (ครั้งแรกของ session) → หน้าต่างขึ้นใต้ cell
   - หน้าต่างเล็กไป: กดลิงก์ **เปิด SEROP AI Trainer ในแท็บใหม่** ใต้หน้าต่าง
   - ติ๊ก `MOUNT_DRIVE` ก่อนกด ▶ ถ้าจะอ่าน zip จาก Google Drive และเก็บสำเนาโมเดลไว้ใน `MyDrive/serop_models/`
3. ทำตามแท็บในหน้าต่าง (ธีมส้ม-ขาวเดียวกับเว็บ SEROP — แท็บแบบปุ่ม, การ์ดเป็นขั้น ๆ, แดชบอร์ดความคืบหน้าสด):

| แท็บ | ทำอะไร |
|---|---|
| **ข้อมูล** | เลือกงาน → อัปโหลด zip ที่ส่งออกจาก **SEROP AI Studio** → **เตรียมข้อมูล** (ดูจำนวนภาพต่อคลาส + ภาพตัวอย่าง + คำเตือน) |
| **เทรน** | ตั้งค่า (มีค่าแนะนำให้แล้ว) → **เริ่มเทรน** → ดูความคืบหน้า กราฟ และ log สด; **หยุด** = จบก่อนกำหนดแล้วใช้ผลที่ดีที่สุดตอนนั้น |
| **ผลลัพธ์** | ความแม่นยำ (float32 บน PC เทียบ int8 บนบอร์ด), ตารางสับสน/กราฟ, ดาวน์โหลด `esp_model_cls.zip` หรือ `esp_model_det.zip` |
| **ลองใช้** | อัปโหลด/วาง/ถ่ายภาพจากเว็บแคม แล้วดูว่าโมเดลตอบอะไร |

4. ใส่โมเดลลงบอร์ดจากหน้าเว็บ: เสียบบอร์ด ESP-AI ทาง USB → [SeRop IDE › AI Studio](https://serop-ide.web.app/#/ai) (Chrome/Edge) → **เชื่อมต่อ** → แท็บ **ใส่โมเดล** → ลาก `esp_model_cls.zip` / `esp_model_det.zip` มาวาง (ไม่ต้องแตก zip) → **เขียนลงบอร์ด**
   - ไม่ต้อง build หรือ flash firmware ใหม่ — บอร์ดเก็บโมเดลใน partition `models` ตรวจ crc แล้วสลับไปโหมดนั้นเอง
   - ครั้งแรกครั้งเดียว: บอร์ดต้องเป็น firmware ESP-AI 0.8.0 ขึ้นไป (`idf.py flash` เขียน partition table ที่มีที่เก็บโมเดล)
   - บอร์ด flash 8 MB เก็บจำแนกภาพ (~2.4 MB) กับตรวจจับ (~0.7 MB) พร้อมกันไม่พอ — หน้าเว็บถามก่อนลบอีกตัว; บอร์ด 16 MB เก็บได้ทั้งคู่

## งานที่เทรนได้

| งาน | โมเดลตอบอะไร | zip จาก SEROP AI Studio | โมเดล | บนบอร์ด |
|---|---|---|---|---|
| **จำแนกภาพ** (classification) | ทั้งภาพเป็นคลาสอะไร | `dataset.zip` (ส่งออก → Classification) | MobileNetV2 | ~130 ms ที่ 128×128 |
| **ตรวจจับวัตถุ** (detection) | มีวัตถุอะไร อยู่ตรงไหน | `yolo.zip` (ส่งออก → Detection) | ESPDet-Pico ([esp-detection](https://github.com/espressif/esp-detection)) | ~130 ms ที่ 224×224 |

- หลาย zip รวมกันได้ — คลาสชื่อเดียวกันรวมเป็นคลาสเดียว
- จำแนกภาพมี **ชุดตัวอย่าง (ดอกไม้)** ไว้ลองระบบโดยไม่ต้องมี dataset
- โมเดลถูก quantize เป็น int8 (`.espdl`) ด้วย [ESP-PPQ](https://github.com/espressif/esp-ppq) พร้อมฝังค่าทดสอบ → firmware รัน self-test ตอนโหลดโมเดลเพื่อยืนยันว่าผลบนบอร์ดตรงกับ PC

## โครงสร้าง

| ไฟล์ | หน้าที่ |
|---|---|
| `SEROP_AI_Trainer.ipynb` | โน้ตบุ๊ก cell เดียว: clone repo นี้ → `serop_trainer.launch()` |
| `serop_trainer/setup_env.py` | ติดตั้ง gradio, esp-ppq, esp-detection, ultralytics, onnx, ฟอนต์ไทย (ข้ามถ้าติดตั้งแล้วใน session) |
| `serop_trainer/ui.py` | หน้าต่าง GUI (Gradio): 4 แท็บ + แดชบอร์ดที่อัปเดตทุก 1 วินาที |
| `serop_trainer/theme.py` | ธีมส้ม-ขาวของ SEROP (ฟอนต์ Kanit, สีแบรนด์), CSS, ส่วนหัวมีโลโก้ + มาสคอต, การ์ดติดตั้งใต้ cell |
| `serop_trainer/icons.py` | ไอคอน [Lucide](https://lucide.dev) ชุดเดียวกับเว็บ SEROP (แทนอีโมจิ) — `svg()` ใน HTML, คลาส `.i-<ชื่อ>` ในปุ่ม/แท็บ/ตัวเลือก/Markdown |
| `assets/` | โลโก้ SEROP และภาพมาสคอต (ฝังในหน้าเป็น data URI) |
| `serop_trainer/data.py` | แตก zip + รวมหลาย zip + แบ่ง train/val + ภาพตัวอย่าง |
| `serop_trainer/cls.py` | จำแนกภาพ: เทรน 2 ขั้น → quantize → ทดสอบ int8 |
| `serop_trainer/det.py` | ตรวจจับวัตถุ: เทรน ESPDet-Pico → ONNX → quantize → เทียบ int8 |
| `serop_trainer/common.py` | งานเบื้องหลัง (thread) + log + วาดภาพ |
| `legacy/train_esp_model.ipynb` | โน้ตบุ๊กแบบหลาย cell รุ่นเดิม (เก็บไว้อ้างอิง) |

การเทรนรันใน thread เบื้องหลัง — ปิด/เปิดหน้าต่างใหม่ระหว่างเทรนได้ (แต่อย่าปิดแท็บ Colab) รัน cell ซ้ำ = ดึงโค้ดล่าสุดแล้วเปิดหน้าต่างใหม่

### สิ่งที่ต้องตรงกับ firmware
- จำแนกภาพ: ตัดกลางเป็นจัตุรัส → ย่อแบบ nearest → normalize ImageNet (`MEAN/STD` ใน `cls.py` = `main/classifier.cpp`)
- ตรวจจับวัตถุ: letterbox ขอบเทา 114, RGB ÷ 255, output 6 ตัว `box0..2 / score0..2` (= `ESPDetPostProcessor` ของ ESP-DL)
