"""หน้าต่าง GUI (Gradio) หน้าตาแบบเว็บ SEROP: ข้อมูล → เทรน → ผลลัพธ์ → ลองใช้ (ไอคอน Lucide ไม่ใช้อีโมจิ)"""
import html
import os
import shutil
import time
from pathlib import Path
from types import SimpleNamespace

import gradio as gr

from . import cls as CLS
from . import data as D
from . import det as DET
from . import theme as TH
from .theme import ico
from .common import WORK, Job, elapsed

MODEL_ROOT = Path("/content/esp_model")
DRIVE_DIR = Path("/content/drive/MyDrive/serop_models")

S = SimpleNamespace(ds=None, job=Job(), test=None, result=None)

TASKS = [("จำแนกภาพ — ทั้งภาพเป็นอะไร", "cls"), ("ตรวจจับวัตถุ — มีอะไร อยู่ตรงไหน", "det")]
CLS_SIZES = [("96 × 96 · เร็วสุด ~80 ms", 96), ("128 × 128 · สมดุล ~130 ms", 128),
             ("160 × 160 · ~200 ms", 160), ("224 × 224 · แม่นสุด ~440 ms", 224)]
DET_SIZES = [("224 × 224 — มาตรฐาน esp-detection (~130 ms) · แนะนำ", "224x224"),
             ("192 × 256 — สัดส่วน 4:3 เท่ากล้อง ไม่มีขอบเทา", "192x256"),
             ("160 × 160 — เร็วขึ้น แต่วัตถุเล็กหายง่าย", "160x160"), ("192 × 192", "192x192"),
             ("256 × 256", "256x256"), ("224 × 288", "224x288")]
NEXT_STEPS = """
<div class='hint' style='font-size:14px;line-height:1.7'>
{icon}<b>นำไปใช้กับบอร์ด</b><br>
1. กดดาวน์โหลด zip ด้านบนลงเครื่อง (<b>ไม่ต้องแตก zip</b>)<br>
2. เสียบบอร์ด ESP-AI ทาง USB → เปิด <a href='https://serop-ide.web.app/#/ai' target='_blank'>SeRop IDE › AI Studio</a> (Chrome/Edge) → <b>เชื่อมต่อ</b>
   → แท็บ <b>ใส่โมเดล</b> → ลาก zip มาวาง → <b>เขียนลงบอร์ด</b> (~10–30 วินาที ไม่ต้อง build/flash firmware)<br>
3. บอร์ดตรวจ crc รัน self-test เทียบกับผลบน PC แล้วสลับไปโหมด{kind_name}ให้เอง — ดูผลสดที่แท็บ <b>กล้อง</b>
   แล้วเขียนโปรแกรมหุ่นด้วยบล็อก <b>กล้อง AI</b>{drive}
</div>"""


# ---------------------------------------------------------------- ① ข้อมูล

def _sources(is_cls):
    s = [("อัปโหลด zip", "upload"), ("Google Drive", "drive")]
    return s + [("ชุดตัวอย่าง (ดอกไม้)", "demo")] if is_cls else s


def on_task(task):
    is_cls = task == "cls"
    return (gr.update(visible=is_cls), gr.update(visible=not is_cls),
            gr.update(choices=_sources(is_cls), value="upload"),
            gr.update(label=("dataset.zip — SEROP AI Studio › ส่งออก › Classification" if is_cls
                                     else "yolo.zip — SEROP AI Studio › ส่งออก › Detection")))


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
    return (S.ds.summary + "\n\n**พร้อมแล้ว** — ไปแท็บ **เทรน** ต่อได้เลย", gr.update(value=S.ds.previews, visible=True),
            gr.update(interactive=True), gr.update(visible=False))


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
        raise gr.Error("ยังไม่ได้เตรียมข้อมูล — ไปแท็บ ข้อมูล ก่อน")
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
        S.job.log("[หยุด] ขอหยุด — รอจบรอบปัจจุบัน แล้วจะ export ผลที่ดีที่สุดให้")
    return gr.update(interactive=False)


def _dash(job):
    """แดชบอร์ด: สถานะ + แถบความคืบหน้า + 4 ช่องตัวเลข"""
    if job.status == "idle":
        return TH.empty("mascot_think.webp", "พร้อมเทรนเมื่อเตรียมข้อมูลแล้ว",
                        f"ทำแท็บ <b>ข้อมูล</b> → ตั้งค่าด้านซ้าย (ค่าที่มีป้าย <b>แนะนำ</b>) → กด <b>{ico('play')} เริ่มเทรน</b>")
    label = {"running": ico("loader-circle", "spin") + "กำลังทำงาน", "done": ico("circle-check") + "เสร็จแล้ว",
             "error": ico("circle-x") + "ไม่สำเร็จ"}[job.status]
    pct = int(job.progress * 100)
    with job.lock:
        hist = list(job.history)
    series = hist[0][1] if hist else ""
    vals = [v for _, s, v in hist if s == series]
    epochs = max((e for e, _, _ in hist), default=0)
    best = f"{max(vals):.1f}%" if vals else "—"
    best_name = {"val accuracy %": "ดีที่สุด (val acc)", "mAP50 %": "ดีที่สุด (mAP50)"}.get(series, "ดีที่สุด")
    msg = html.escape(job.error if job.status == "error" else job.stage)
    return f"""
<div class='dash'>
  <div class='dash-top'><span class='state {job.status}'>{label}</span>
    <span class='stage'>{html.escape(job.name)} · {msg}</span></div>
  <div class='bar {job.status}'><div style='width:{max(pct, 2)}%'></div></div>
  <div class='tiles'>
    <div class='tile'><b class='hl'>{pct}%</b><span>ความคืบหน้า</span></div>
    <div class='tile'><b>{best}</b><span>{best_name}</span></div>
    <div class='tile'><b>{epochs or '—'}</b><span>epoch ที่เสร็จ</span></div>
    <div class='tile'><b>{elapsed(job.t0, job.t1)}</b><span>เวลาที่ใช้</span></div>
  </div>
</div>"""


def _plot(job):
    import pandas as pd

    with job.lock:
        rows = list(job.history)
    return pd.DataFrame(rows, columns=["epoch", "series", "value"])


def on_tick(seen):
    """ทุก 1 วินาที: อัปเดตเฉพาะส่วนที่เปลี่ยน; งานจบครั้งแรก -> เติมขั้นผลลัพธ์แล้วสลับไปให้ดู"""
    job = S.job
    seen = dict(seen or {})
    log_txt = job.text()
    n_hist = len(job.history)
    out = [_dash(job),
           _plot(job) if seen.get("hist") != (job.version, n_hist) else gr.update(),
           log_txt if seen.get("log") != (job.version, len(log_txt), log_txt[-80:]) else gr.update()]
    seen["hist"] = (job.version, n_hist)
    seen["log"] = (job.version, len(log_txt), log_txt[-80:])
    banner = res_md = res_next = res_file = res_gal = tabs = gr.update()
    start = stop = gr.update()
    if job.status in ("done", "error") and seen.get("finished") != job.version:
        seen["finished"] = job.version
        start, stop = gr.update(interactive=True), gr.update(interactive=False)
        if job.status == "done":
            r = job.result
            S.result, S.test = r, r["test"]
            banner = TH.empty("mascot_cheer.webp", "เทรนเสร็จแล้ว!",
                              f"ใช้เวลา {elapsed(job.t0, job.t1)} · ได้ไฟล์ <b>{Path(r['zip']).name}</b> พร้อมใส่บอร์ด · "
                              "ลองโมเดลกับภาพของเราได้ที่แท็บ <b>ลองใช้</b>", icon="party-popper")
            drive = f"<br>{ico('cloud')} สำเนาใน Google Drive: <code>{html.escape(r['drive'])}</code>" if r.get("drive") else ""
            res_md, res_next = r["summary"], NEXT_STEPS.format(kind_name="จำแนกภาพ" if r["kind"] == "cls" else "ตรวจจับวัตถุ", drive=drive, icon=ico("cpu"))
            res_file, res_gal = gr.update(value=r["zip"], visible=True), gr.update(value=r["images"], visible=True)
            tabs = gr.Tabs(selected="result")
        else:
            banner = TH.empty("mascot_think.webp", "เทรนไม่สำเร็จ",
                              f"<code>{html.escape(job.error)}</code><br>ดูรายละเอียดใน log ที่แท็บ เทรน", icon="triangle-alert")
            res_md = ""
    return [*out, banner, res_md, res_next, res_file, res_gal, tabs, start, stop, seen]


# ---------------------------------------------------------------- ④ ลองใช้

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
    with gr.Blocks(title="SEROP AI Trainer", theme=TH.theme(), css=TH.CSS, js=TH.JS) as demo:
        gr.HTML(TH.hero(env))
        with gr.Tabs() as tabs:
            # ---------------- ① ข้อมูล
            with gr.Tab("ข้อมูล", id="data"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=5, elem_classes="card"):
                        gr.HTML(TH.sec(1, "เลือกงาน"))
                        task = gr.Radio(TASKS, value="cls", show_label=False, elem_classes="choice")
                        gr.HTML(TH.sec(2, "ข้อมูลจาก", "รวมหลาย zip ได้"))
                        src = gr.Radio(_sources(True), value="upload", show_label=False, elem_classes="choice")
                        files = gr.File(label="dataset.zip — SEROP AI Studio › ส่งออก › Classification",
                                        file_count="multiple", file_types=[".zip"], type="filepath", height=150)
                        drive_glob = gr.Textbox("/content/drive/MyDrive/serop/*.zip", label="ไฟล์ใน Google Drive (ใช้ * ได้)",
                                                visible=False)
                        gr.HTML(f"<div class='hint'>{ico('lightbulb')} คลาสชื่อเดียวกันจากหลาย zip รวมเป็นคลาสเดียว — เช่น zip เดิม + zip คลาส "
                                "<code>empty</code> (ฉากว่าง) ช่วยให้โมเดลตอบ 'ไม่มีวัตถุ' ได้</div>")
                        prep = gr.Button("เตรียมข้อมูล", variant="primary", size="lg", elem_classes="ib ib-search")
                    with gr.Column(scale=7, elem_classes="card"):
                        gr.HTML(TH.sec(3, "สรุปข้อมูล"))
                        data_empty = gr.HTML(TH.empty("mascot_wave.webp", "ยังไม่มีข้อมูล",
                                                      "อัปโหลด zip ที่ส่งออกจาก <b>SEROP AI Studio</b> แล้วกด "
                                                      "<b>เตรียมข้อมูล</b> — จะเห็นจำนวนภาพต่อคลาส ภาพตัวอย่าง และคำแนะนำ"))
                        data_md = gr.Markdown(elem_classes="metric")
                        data_gal = gr.Gallery(show_label=False, columns=4, height=330, object_fit="contain", visible=False)

            # ---------------- ② เทรน
            with gr.Tab("เทรน", id="train"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=5, elem_classes="card"):
                        gr.HTML(TH.sec("settings", "ตั้งค่า", "มีค่าแนะนำให้แล้ว"))
                        with gr.Column(visible=True) as g_cls:
                            gr.HTML(f"<div class='hint'>{ico('tag')} <b>จำแนกภาพ</b> — MobileNetV2 (เริ่มจาก ImageNet) เทรน 2 ขั้น "
                                    "แล้ว quantize เป็น int8</div>")
                            img_size = gr.Radio(CLS_SIZES, value=128, label="ขนาดภาพเข้าโมเดล (ใหญ่ = แม่นขึ้น แต่ช้าลงบนบอร์ด)",
                                                elem_classes="choice rec")
                            ep_head = gr.Slider(1, 20, 5, step=1, label="ขั้นที่ 1 · รอบเทรนเฉพาะหัว")
                            ep_ft = gr.Slider(0, 60, 15, step=1, label="ขั้นที่ 2 · รอบ fine-tune ทั้งโมเดล")
                            hflip = gr.Checkbox(True, label="สุ่มกลับซ้าย-ขวา (ปิดถ้าซ้าย/ขวามีความหมาย เช่น ลูกศร)")
                            tqt = gr.Checkbox(False, label="ปรับ quantization ละเอียด (TQT) — ใช้เมื่อ int8 ตกมาก, ช้าขึ้น 5–10 นาที")
                        with gr.Column(visible=False) as g_det:
                            gr.HTML(f"<div class='hint'>{ico('scan-search')} <b>ตรวจจับวัตถุ</b> — ESPDet-Pico จาก "
                                    "<a href='https://github.com/espressif/esp-detection' target='_blank'>esp-detection</a> "
                                    "ใช้เวลาหลายสิบนาทีบน T4</div>")
                            det_size = gr.Dropdown(DET_SIZES, value="224x224", label="ขนาดภาพเข้าโมเดล (สูง × กว้าง)")
                            det_epochs = gr.Slider(10, 600, 300, step=10, label="จำนวนรอบ (epoch) สูงสุด")
                            det_patience = gr.Slider(10, 200, 60, step=10, label="หยุดเองถ้าไม่ดีขึ้นติดกันกี่รอบ")
                            det_batch = gr.Radio([8, 16, 32, 64], value=32, label="batch")
                            det_pre = gr.Checkbox(True, label="เริ่มจากน้ำหนักของ Espressif (ช่วยมากเมื่อภาพน้อย)")
                        with gr.Row():
                            start = gr.Button("เริ่มเทรน", variant="primary", size="lg", interactive=False, scale=3,
                                              elem_classes="ib ib-play")
                            stop = gr.Button("หยุด", variant="stop", size="lg", interactive=False, scale=2,
                                             elem_classes="ib ib-stop")
                        gr.HTML(f"<div class='hint'>{ico('info')} <b>หยุด</b> = จบก่อนกำหนด แล้ว export ผลที่ดีที่สุดตอนนั้นให้ · "
                                "ปิดหน้าต่างนี้ได้ การเทรนยังเดินต่อ แต่<b>อย่าปิดแท็บ Colab</b></div>")
                    with gr.Column(scale=7):
                        with gr.Column(elem_classes="card"):
                            gr.HTML(TH.sec("activity", "ความคืบหน้า"))
                            dash = gr.HTML(_dash(S.job))
                            plot = gr.LinePlot(_plot(S.job), x="epoch", y="value", color="series", height=230,
                                               show_label=False, y_lim=[0, 100], x_title="epoch", y_title="%",
                                               color_map={"val accuracy %": TH.BRAND[500], "mAP50 %": TH.BRAND[500],
                                                          "mAP50-95 %": TH.MUTED})
                        with gr.Column(elem_classes="card"):
                            gr.HTML(TH.sec("terminal", "log"))
                            log = gr.Textbox(show_label=False, lines=14, max_lines=14, autoscroll=True,
                                             interactive=False, elem_id="console")

            # ---------------- ③ ผลลัพธ์
            with gr.Tab("ผลลัพธ์", id="result"):
                with gr.Column(elem_classes="card"):
                    banner = gr.HTML(TH.empty("mascot_think.webp", "ยังไม่มีผล", "เทรนที่แท็บ <b>เทรน</b> ก่อน "
                                              "แล้วผลกับไฟล์สำหรับบอร์ดจะมาอยู่ที่นี่"))
                with gr.Row(equal_height=False):
                    with gr.Column(scale=5, elem_classes="card"):
                        gr.HTML(TH.sec("trophy", "ความแม่นยำ"))
                        res_md = gr.Markdown(elem_classes="metric")
                        res_file = gr.File(label="ไฟล์สำหรับ ESP32-S3 (ดาวน์โหลด)", interactive=False, visible=False,
                                           elem_classes="download")
                        res_next = gr.HTML()
                    with gr.Column(scale=7, elem_classes="card"):
                        gr.HTML(TH.sec("chart-spline", "กราฟ & ภาพผล"))
                        res_gal = gr.Gallery(show_label=False, columns=2, height=520, object_fit="contain", visible=False)

            # ---------------- ④ ลองใช้
            with gr.Tab("ลองใช้", id="try"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=6, elem_classes="card"):
                        gr.HTML(TH.sec("camera", "ภาพทดสอบ", "อัปโหลด / วาง / เว็บแคม"))
                        img_in = gr.Image(type="pil", show_label=False, sources=["upload", "clipboard", "webcam"], height=380)
                    with gr.Column(scale=6, elem_classes="card"):
                        gr.HTML(TH.sec("bot", "โมเดลตอบว่า"))
                        out_label = gr.Label(num_top_classes=3, show_label=False)
                        out_img = gr.Image(show_label=False, visible=False, height=380)
                        out_md = gr.Markdown(elem_classes="metric")

        gr.HTML(f"<div style='text-align:center;color:{TH.FAINT};font-size:12px;padding:10px'>"
                "SEROP · Sequential Robot Pathway Learning — ESP-AI Trainer</div>")

        seen = gr.State({})
        timer = gr.Timer(1.0)

        task.change(on_task, task, [g_cls, g_det, src, files])
        src.change(on_source, src, [files, drive_glob])
        prep.click(on_prepare, [task, src, files, drive_glob], [data_md, data_gal, start, data_empty])
        start.click(on_start, [task, img_size, hflip, ep_head, ep_ft, tqt, det_size, det_epochs, det_batch,
                               det_patience, det_pre], [start, stop])
        stop.click(on_stop, None, stop)
        timer.tick(on_tick, seen, [dash, plot, log, banner, res_md, res_next, res_file, res_gal, tabs, start, stop, seen],
                   show_progress="hidden")
        img_in.change(on_try, img_in, [out_label, out_img, out_md])
        # เปิดหน้าใหม่ระหว่างเทรน: ปุ่มต้องตรงกับสถานะจริง
        demo.load(lambda: (gr.update(interactive=S.ds is not None and not S.job.running),
                           gr.update(interactive=S.job.running)), None, [start, stop])
    return demo
