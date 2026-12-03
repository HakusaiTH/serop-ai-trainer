"""หน้าต่าง GUI (Gradio): ① ข้อมูล → ② เทรน → ③ ผลลัพธ์ & ดาวน์โหลด → ④ ลองกับภาพ"""
import os
import shutil
import time
from pathlib import Path
from types import SimpleNamespace

import gradio as gr

from . import cls as CLS
from . import data as D
from . import det as DET
from .common import WORK, Job, elapsed

MODEL_ROOT = Path("/content/esp_model")
DRIVE_DIR = Path("/content/drive/MyDrive/serop_models")

S = SimpleNamespace(ds=None, job=Job(), test=None, result=None)

CSS = """
.gradio-container {max-width: 1180px !important}
#bar {height: 14px; border-radius: 7px; background: var(--neutral-200); overflow: hidden}
#bar > div {height: 100%; background: var(--color-accent); transition: width .5s}
.status-line {display:flex; justify-content:space-between; font-size: 14px; margin: 4px 2px 0}
"""

CLS_SIZES = [("96 × 96 — เร็วสุด (~80 ms/ภาพ บนบอร์ด)", 96), ("128 × 128 — สมดุล (~130 ms) แนะนำ", 128),
             ("160 × 160 — (~200 ms)", 160), ("224 × 224 — แม่นสุด (~440 ms)", 224)]
DET_SIZES = [("224 × 224 — มาตรฐานของ esp-detection (~130 ms) แนะนำ", "224x224"),
             ("192 × 256 — สัดส่วน 4:3 เท่ากล้อง ไม่มีขอบเทา", "192x256"),
             ("160 × 160 — เร็วขึ้น แต่วัตถุเล็กหายง่าย", "160x160"), ("192 × 192", "192x192"),
             ("256 × 256", "256x256"), ("224 × 288", "224x288")]


def header(env):
    gpu = (f"🟢 GPU **{env['gpu']}**" if env.get("gpu") else
           "🔴 **ไม่มี GPU** — เทรนช้ามาก: Runtime → Change runtime type → **T4 GPU** แล้วรัน cell ใหม่")
    return (f"# 🤖 SEROP AI Trainer\nเทรนโมเดลสำหรับ **ESP32-S3 CAM** (SEROP ESP-AI) จาก dataset ที่ส่งออกจาก **SEROP AI Studio**  \n"
            f"{gpu} · torch {env.get('torch')} · esp-ppq {env.get('esp_ppq')} · ultralytics {env.get('ultralytics')}")


# ---------------------------------------------------------------- ① ข้อมูล

def on_task(task):
    is_cls = task == "cls"
    return (gr.update(visible=is_cls), gr.update(visible=not is_cls),
            gr.update(choices=_sources(is_cls), value="upload"),
            gr.update(label="zip จาก SEROP AI Studio — " + ("dataset.zip (ส่งออก → Classification)" if is_cls
                                                             else "yolo.zip (ส่งออก → Detection)")))


def _sources(is_cls):
    s = [("อัปโหลด zip (เลือกหลายไฟล์ได้)", "upload"), ("จาก Google Drive", "drive")]
    return s + [("ชุดตัวอย่าง: ดอกไม้ 5 ชนิด (ลองระบบ)", "demo")] if is_cls else s


def on_source(src):
    return gr.update(visible=src == "upload"), gr.update(visible=src == "drive")


def on_prepare(task, src, files, drive_glob):
    if S.job.running:
        raise gr.Error("กำลังเทรนอยู่ — รอให้เสร็จหรือกดหยุดก่อน")
    if src == "drive" and not os.path.isdir("/content/drive/MyDrive"):
        raise gr.Error("ยังไม่ได้เปิด Google Drive: ติ๊ก MOUNT_DRIVE ใน cell แล้วรัน cell ใหม่")
    try:
        zips = D.collect_zips(files if src == "upload" else None, drive_glob if src == "drive" else None)
        S.ds = D.prepare(task, zips, demo=src == "demo")
    except Exception as e:  # noqa: BLE001
        raise gr.Error(str(e)) from e
    return S.ds.summary + "\n\n➡️ ไปแท็บ **② เทรน**", S.ds.previews, gr.update(interactive=True)


# ---------------------------------------------------------------- ② เทรน

def _pipeline(ds, cfg):
    def run(job):
        kind = ds.task
        out_dir = MODEL_ROOT / kind
        shutil.rmtree(out_dir, ignore_errors=True)
        out_dir.mkdir(parents=True)
        res = (CLS if kind == "cls" else DET).train(job, ds, cfg, str(out_dir))
        (out_dir / "labels.txt").write_text("\n".join(res["classes"]) + "\n", encoding="utf-8")
        (out_dir / "train_info.txt").write_text(res["info"], encoding="utf-8")
        z = shutil.make_archive(str(MODEL_ROOT.parent / f"esp_model_{kind}"), "zip", root_dir=str(MODEL_ROOT), base_dir=kind)
        res["zip"] = z
        job.log("ไฟล์สำหรับ ESP:", z, sorted(os.listdir(out_dir)))
        if os.path.isdir("/content/drive/MyDrive"):
            DRIVE_DIR.mkdir(parents=True, exist_ok=True)
            dst = DRIVE_DIR / f"esp_model_{kind}_{time.strftime('%Y%m%d_%H%M')}.zip"
            shutil.copy(z, dst)
            res["drive"] = str(dst)
            job.log("สำเนาใน Google Drive:", dst)
        return res

    return run


def on_start(task, img_size, hflip, ep_head, ep_ft, tqt, det_size, det_epochs, det_batch, det_patience, det_pre):
    ds = S.ds
    if ds is None:
        raise gr.Error("ยังไม่ได้เตรียมข้อมูล — ไปแท็บ ① ข้อมูล ก่อน")
    if ds.task != task:
        raise gr.Error("เปลี่ยนงานหลังเตรียมข้อมูลแล้ว — กด 'เตรียมข้อมูล' ใหม่")
    if S.job.running:
        raise gr.Error("กำลังเทรนอยู่")
    if task == "cls":
        cfg = dict(img_size=img_size, hflip=hflip, epochs_head=ep_head, epochs_ft=ep_ft, use_tqt=tqt)
    else:
        cfg = dict(size=det_size, epochs=det_epochs, batch=det_batch, patience=det_patience, pretrained=det_pre)
    S.test = None
    S.job.start("จำแนกภาพ" if task == "cls" else "ตรวจจับวัตถุ", _pipeline(ds, cfg))
    return gr.update(interactive=False), gr.update(interactive=True)


def on_stop():
    if S.job.running:
        S.job.stop_req = True
        S.job.log("■ ขอหยุด — รอจบรอบปัจจุบัน แล้วจะ export ผลที่ดีที่สุดให้")
    return gr.update(interactive=False)


def _status_html(job):
    if job.status == "idle":
        return "<div class='status-line'><span>ยังไม่ได้เริ่ม</span></div>"
    icon = {"running": "⏳", "done": "✅", "error": "❌"}[job.status]
    pct = int(job.progress * 100)
    msg = job.error if job.status == "error" else job.stage
    return (f"<div id='bar'><div style='width:{pct}%'></div></div>"
            f"<div class='status-line'><span>{icon} {job.name}: {msg}</span>"
            f"<span>{pct}% · {elapsed(job.t0)}</span></div>")


def _plot(job):
    import pandas as pd

    with job.lock:
        rows = list(job.history)
    return pd.DataFrame(rows, columns=["epoch", "series", "value"])


def on_tick(seen):
    """ทุก 1 วินาที: อัปเดตเฉพาะส่วนที่เปลี่ยน; งานจบครั้งแรก -> เติมแท็บผลลัพธ์แล้วสลับไปให้ดู"""
    job = S.job
    seen = dict(seen or {})
    log_txt = job.text()
    n_hist = len(job.history)
    out = [_status_html(job),
           _plot(job) if seen.get("hist") != (job.version, n_hist) else gr.update(),
           log_txt if seen.get("log") != (job.version, len(log_txt), log_txt[-80:]) else gr.update()]
    seen["hist"] = (job.version, n_hist)
    seen["log"] = (job.version, len(log_txt), log_txt[-80:])
    res_md = res_file = res_gal = tabs = gr.update()
    start = stop = gr.update()
    if job.status in ("done", "error") and seen.get("finished") != job.version:
        seen["finished"] = job.version
        start, stop = gr.update(interactive=True), gr.update(interactive=False)
        if job.status == "done":
            r = job.result
            S.result, S.test = r, r["test"]
            where = (f"\n\n☁️ สำเนาอยู่ใน Google Drive: `{r['drive']}`" if r.get("drive") else "")
            res_md = (r["summary"] + "\n\n---\n### นำไปใช้\n"
                      f"1. ดาวน์โหลด **{Path(r['zip']).name}** ด้านล่าง{where}\n"
                      "2. แตก zip ไว้ที่ `02_Software/01_ESP/02_ESP-AI/main/model/` → ได้โฟลเดอร์ "
                      f"`{r['kind']}/` (ข้างในมี `model.espdl` + `labels.txt`)\n"
                      "3. `idf.py build flash` → เปิด SEROP AI Studio เลือกโหมดที่หน้า **กล้อง** "
                      "(ฝังทั้งจำแนกภาพและตรวจจับพร้อมกันได้)\n"
                      "4. ตอนบอร์ดโหลดโมเดลจะรัน self-test เทียบกับผลบน PC — ดูผลที่การ์ด **บอร์ด** ในแอป")
            res_file, res_gal = r["zip"], r["images"]
            tabs = gr.Tabs(selected="result")
        else:
            res_md = f"### ❌ ไม่สำเร็จ\n`{job.error}`\n\nดูรายละเอียดใน log ที่แท็บ ② เทรน"
    return [*out, res_md, res_file, res_gal, tabs, start, stop, seen]


# ---------------------------------------------------------------- ④ ลองกับภาพ

def on_try(img):
    if img is None:
        return gr.update(), gr.update(), ""
    if S.test is None:
        raise gr.Error("ยังไม่มีโมเดล — เทรนให้เสร็จก่อน")
    if S.test["task"] == "cls":
        probs, table = CLS.predict(S.test, img)
        return gr.update(value=probs, visible=True), gr.update(visible=False), table
    out, msg = DET.predict(S.test, img)
    return gr.update(visible=False), gr.update(value=out, visible=True), msg + " (โมเดล float32)"


# ---------------------------------------------------------------- ประกอบหน้าต่าง

def build(env):
    WORK.mkdir(parents=True, exist_ok=True)
    with gr.Blocks(title="SEROP AI Trainer", theme=gr.themes.Soft(primary_hue="orange"), css=CSS) as demo:
        gr.Markdown(header(env))
        with gr.Tabs() as tabs:
            with gr.Tab("① ข้อมูล", id="data"):
                task = gr.Radio([("จำแนกภาพ (classification) — ทั้งภาพเป็นอะไร", "cls"),
                                 ("ตรวจจับวัตถุ (detection) — มีอะไร อยู่ตรงไหน", "det")], value="cls", label="งาน")
                src = gr.Radio(_sources(True), value="upload", label="ข้อมูลจาก")
                files = gr.File(label="zip จาก SEROP AI Studio — dataset.zip (ส่งออก → Classification)",
                                file_count="multiple", file_types=[".zip"], type="filepath")
                drive_glob = gr.Textbox("/content/drive/MyDrive/serop/*.zip", label="ไฟล์ใน Google Drive (ใช้ * ได้)",
                                        visible=False)
                gr.Markdown("หลาย zip รวมกันได้ — คลาสชื่อเดียวกันรวมเป็นคลาสเดียว (เช่น zip เดิม + zip คลาส `empty`)")
                prep = gr.Button("เตรียมข้อมูล", variant="primary")
                data_md = gr.Markdown()
                data_gal = gr.Gallery(label="ตัวอย่างภาพ", columns=4, height=360, object_fit="contain")

            with gr.Tab("② เทรน", id="train"):
                with gr.Group(visible=True) as g_cls:
                    gr.Markdown("**จำแนกภาพ** — MobileNetV2 (เริ่มจากน้ำหนัก ImageNet) เทรน 2 ขั้น แล้ว quantize เป็น int8")
                    img_size = gr.Radio(CLS_SIZES, value=128, label="ขนาดภาพเข้าโมเดล (ใหญ่ = แม่นขึ้นแต่ช้าลงบนบอร์ด)")
                    with gr.Row():
                        ep_head = gr.Slider(1, 20, 5, step=1, label="ขั้นที่ 1: รอบเทรนเฉพาะหัว")
                        ep_ft = gr.Slider(0, 60, 15, step=1, label="ขั้นที่ 2: รอบ fine-tune ทั้งโมเดล")
                    with gr.Row():
                        hflip = gr.Checkbox(True, label="สุ่มกลับซ้าย-ขวา (ปิดถ้าซ้าย/ขวามีความหมาย เช่น ลูกศร)")
                        tqt = gr.Checkbox(False, label="ปรับ quantization ละเอียด (TQT) — ถ้า int8 ตกมาก, ช้าขึ้น 5–10 นาที")
                with gr.Group(visible=False) as g_det:
                    gr.Markdown("**ตรวจจับวัตถุ** — ESPDet-Pico จาก [esp-detection](https://github.com/espressif/esp-detection)")
                    det_size = gr.Dropdown(DET_SIZES, value="224x224", label="ขนาดภาพเข้าโมเดล (สูง × กว้าง)")
                    with gr.Row():
                        det_epochs = gr.Slider(10, 600, 300, step=10, label="จำนวนรอบ (epoch) สูงสุด")
                        det_patience = gr.Slider(10, 200, 60, step=10, label="หยุดเองถ้าไม่ดีขึ้นกี่รอบ")
                    with gr.Row():
                        det_batch = gr.Dropdown([8, 16, 32, 64], value=32, label="batch")
                        det_pre = gr.Checkbox(True, label="เริ่มจากน้ำหนักของ Espressif (ช่วยมากเมื่อภาพน้อย)")
                with gr.Row():
                    start = gr.Button("▶ เริ่มเทรน", variant="primary", interactive=False)
                    stop = gr.Button("■ หยุด แล้วใช้ผลที่ดีที่สุดตอนนี้", variant="stop", interactive=False)
                status = gr.HTML(_status_html(S.job))
                plot = gr.LinePlot(_plot(S.job), x="epoch", y="value", color="series", height=240,
                                   label="ความแม่นบนชุด val ต่อรอบ", y_lim=[0, 100])
                log = gr.Textbox(label="log", lines=16, max_lines=16, autoscroll=True, interactive=False)
                gr.Markdown("ปิดหน้าต่างนี้ได้ — การเทรนยังเดินต่อใน Colab (กลับมาเปิดใหม่จะเห็นความคืบหน้า) "
                            "แต่**อย่าปิดแท็บ Colab** และ Colab ฟรีจะตัดเมื่อไม่ได้ใช้งานนาน ๆ")

            with gr.Tab("③ ผลลัพธ์ & ดาวน์โหลด", id="result"):
                res_md = gr.Markdown("ยังไม่มีผล — เทรนที่แท็บ ② ก่อน")
                res_file = gr.File(label="ไฟล์สำหรับ ESP (แตกไว้ที่ main/model/)", interactive=False)
                res_gal = gr.Gallery(label="กราฟ/ภาพผล", columns=2, height=520, object_fit="contain")

            with gr.Tab("④ ลองกับภาพ", id="try"):
                gr.Markdown("ลองโมเดลที่เพิ่งเทรนกับภาพของเรา (อัปโหลด / วาง / ถ่ายจากกล้องเว็บแคม)")
                with gr.Row():
                    img_in = gr.Image(type="pil", label="ภาพ", sources=["upload", "clipboard", "webcam"], height=360)
                    with gr.Column():
                        out_label = gr.Label(num_top_classes=3, label="ผล int8 (แบบเดียวกับบนบอร์ด)")
                        out_img = gr.Image(label="ผล", visible=False, height=360)
                        out_md = gr.Markdown()

        seen = gr.State({})
        timer = gr.Timer(1.0)

        task.change(on_task, task, [g_cls, g_det, src, files])
        src.change(on_source, src, [files, drive_glob])
        prep.click(on_prepare, [task, src, files, drive_glob], [data_md, data_gal, start])
        start.click(on_start, [task, img_size, hflip, ep_head, ep_ft, tqt, det_size, det_epochs, det_batch,
                               det_patience, det_pre], [start, stop])
        stop.click(on_stop, None, stop)
        timer.tick(on_tick, seen, [status, plot, log, res_md, res_file, res_gal, tabs, start, stop, seen],
                   show_progress="hidden")
        img_in.change(on_try, img_in, [out_label, out_img, out_md])
        # เปิดหน้าใหม่ระหว่างเทรน: ปุ่มต้องตรงกับสถานะจริง
        demo.load(lambda: (gr.update(interactive=S.ds is not None and not S.job.running),
                           gr.update(interactive=S.job.running)), None, [start, stop])
    return demo
