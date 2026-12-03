"""หน้าตาแบบเว็บ SEROP: ขาว + ส้ม, ฟอนต์ Kanit, การ์ดมุมมน, โลโก้ + มาสคอต พี่ SeRop"""
import base64
import functools
import html
from pathlib import Path

ASSETS = Path(__file__).resolve().parent.parent / "assets"

# สีเดียวกับ 02_Serop_IDE/src/index.css
BRAND = {50: "#fff7ed", 100: "#ffedd5", 200: "#fed7aa", 300: "#fdba74", 400: "#fb923c", 500: "#f97316",
         600: "#ea580c", 700: "#c2410c"}
INK, MUTED, FAINT, LINE, WASH = "#1c1917", "#57534e", "#a8a29e", "#ece7e2", "#fffaf5"


@functools.cache
def img(name):
    """ภาพใน assets/ เป็น data URI (ฝังใน HTML ได้เลย ไม่ต้องให้ gradio เสิร์ฟไฟล์)"""
    p = ASSETS / name
    if not p.exists():
        return ""
    mime = "image/webp" if p.suffix == ".webp" else "image/png"
    return f"data:{mime};base64,{base64.b64encode(p.read_bytes()).decode()}"


def theme():
    import gradio as gr

    t = gr.themes.Soft(
        primary_hue=gr.themes.colors.orange,
        secondary_hue=gr.themes.colors.orange,
        neutral_hue=gr.themes.colors.stone,
        font=[gr.themes.GoogleFont("Kanit"), "ui-sans-serif", "system-ui", "sans-serif"],
        font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "ui-monospace", "Consolas", "monospace"],
        radius_size=gr.themes.sizes.radius_lg,
        text_size=gr.themes.sizes.text_md,
    )
    return t.set(
        body_background_fill=WASH,
        body_text_color=INK,
        background_fill_primary="white",
        background_fill_secondary=WASH,
        block_background_fill="white",
        block_border_color=LINE,
        block_border_width="1px",
        block_shadow="none",
        block_label_text_color=MUTED,
        block_title_text_color=INK,
        block_title_text_weight="500",
        border_color_primary=LINE,
        border_color_accent=BRAND[400],
        color_accent=BRAND[500],
        color_accent_soft=BRAND[50],
        input_background_fill="white",
        input_border_color=LINE,
        input_border_color_focus=BRAND[400],
        input_shadow_focus=f"0 0 0 3px {BRAND[100]}",
        button_primary_background_fill=f"linear-gradient(135deg, {BRAND[400]}, {BRAND[500]})",
        button_primary_background_fill_hover=f"linear-gradient(135deg, {BRAND[500]}, {BRAND[600]})",
        button_primary_text_color="white",
        button_primary_border_color=BRAND[500],
        button_primary_shadow="0 8px 20px rgb(249 115 22 / 0.28)",
        button_secondary_background_fill="white",
        button_secondary_background_fill_hover=BRAND[50],
        button_secondary_border_color=LINE,
        button_secondary_text_color=INK,
        button_cancel_background_fill="white",
        button_cancel_background_fill_hover="#fef2f2",
        button_cancel_border_color="#fecaca",
        button_cancel_text_color="#dc2626",
        button_large_radius="14px",
        slider_color=BRAND[500],
        checkbox_background_color_selected=BRAND[500],
        checkbox_border_color_selected=BRAND[500],
        checkbox_label_background_fill_selected=BRAND[50],
        checkbox_label_border_color_selected=BRAND[400],
        checkbox_label_text_color_selected=BRAND[700],
        checkbox_label_background_fill="white",
        checkbox_label_border_color=LINE,
    )


CSS = f"""
.gradio-container {{max-width: 1200px !important; margin: 0 auto !important; background: {WASH} !important}}
footer {{display: none !important}}

/* ---- หัว: โลโก้ + ชื่อ + ชิปสถานะ + มาสคอต */
.hero {{display: flex; align-items: center; gap: 22px; padding: 18px 26px; border-radius: 24px; position: relative;
  overflow: hidden; background: linear-gradient(120deg, #fff 0%, #fff 55%, {BRAND[50]} 100%);
  border: 1px solid {LINE}; box-shadow: 0 1px 2px rgb(28 25 23 / .04), 0 8px 24px rgb(28 25 23 / .05)}}
.hero::after {{content: ""; position: absolute; right: -60px; top: -60px; width: 260px; height: 260px; border-radius: 50%;
  background: radial-gradient(circle, {BRAND[200]} 0%, transparent 70%); opacity: .55}}
.hero .logo {{height: 78px; width: auto; flex: none}}
.hero .txt {{flex: 1; min-width: 0; z-index: 1}}
.hero .eyebrow {{font-size: 12px; letter-spacing: .14em; text-transform: uppercase; color: {BRAND[600]}; font-weight: 600}}
.hero h1 {{margin: 0 !important; font-size: 30px !important; font-weight: 700; color: {INK}; line-height: 1.15}}
.hero h1 span {{color: {BRAND[500]}}}
.hero p {{margin: 4px 0 10px !important; color: {MUTED}; font-size: 15px}}
.chips {{display: flex; flex-wrap: wrap; gap: 6px}}
.chip {{font-size: 12px; padding: 3px 10px; border-radius: 999px; background: white; border: 1px solid {LINE}; color: {MUTED}}}
.chip.ok {{background: #f0fdf4; border-color: #bbf7d0; color: #15803d; font-weight: 500}}
.chip.bad {{background: #fef2f2; border-color: #fecaca; color: #b91c1c; font-weight: 500}}
.hero .mascot {{height: 118px; width: auto; flex: none; z-index: 1; animation: float 3s ease-in-out infinite}}
@keyframes float {{0%,100% {{transform: translateY(0)}} 50% {{transform: translateY(-5px)}}}}
@media (max-width: 720px) {{.hero {{flex-wrap: wrap; padding: 16px}} .hero .mascot {{display: none}} .hero .logo {{height: 56px}}}}

/* ---- แท็บเป็นขั้นตอน */
[role="tablist"] {{gap: 8px; border: none !important; padding: 6px 0 2px; flex-wrap: wrap}}
[role="tablist"] button[role="tab"] {{border: 1px solid {LINE} !important; border-radius: 999px !important; background: white;
  padding: 8px 18px !important; font-size: 15px; color: {MUTED}; font-weight: 500}}
[role="tablist"] button[role="tab"]:hover {{background: {BRAND[50]}; color: {BRAND[700]}}}
[role="tablist"] button[role="tab"][aria-selected="true"] {{background: linear-gradient(135deg, {BRAND[400]}, {BRAND[500]});
  color: white !important; border-color: {BRAND[500]} !important; box-shadow: 0 6px 16px rgb(249 115 22 / .25)}}
[role="tablist"] button[role="tab"][aria-selected="true"]::after {{display: none !important}}
.tabitem {{border: none !important; padding: 10px 0 0 !important; background: transparent !important}}

/* ---- การ์ด */
.card {{background: white !important; border: 1px solid {LINE} !important; border-radius: 20px !important; padding: 18px !important;
  box-shadow: 0 1px 2px rgb(28 25 23 / .04), 0 8px 24px rgb(28 25 23 / .05); gap: 12px !important}}
.card > .block, .card .block {{border-color: {LINE}}}
.sec {{display: flex; align-items: center; gap: 10px; font-size: 17px; font-weight: 600; color: {INK}; margin: 0 0 2px}}
.sec .n {{width: 26px; height: 26px; border-radius: 50%; display: grid; place-items: center; font-size: 13px; color: white;
  background: linear-gradient(135deg, {BRAND[400]}, {BRAND[500]}); box-shadow: 0 4px 10px rgb(249 115 22 / .3)}}
.sec small {{font-weight: 400; color: {FAINT}; font-size: 13px; margin-left: auto}}
.hint {{font-size: 13px; color: {MUTED}; background: {BRAND[50]}; border: 1px dashed {BRAND[200]}; border-radius: 12px; padding: 8px 12px}}

/* ตัวเลือกแบบการ์ด (งาน / ขนาดภาพ) */
.choice .wrap {{display: grid !important; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 8px}}
.choice label {{padding: 12px 14px !important; border-radius: 14px !important; font-size: 14px}}

/* ตัวจับเวลาอัปเดตทุก 1 วินาที: ไม่ให้ Gradio หรี่ส่วนที่กำลังอัปเดต (กะพริบ) */
.gradio-container .pending {{opacity: 1 !important; transition: none !important}}

/* ---- แดชบอร์ดการเทรน */
.dash {{display: flex; flex-direction: column; gap: 12px}}
.dash-top {{display: flex; align-items: center; gap: 10px; flex-wrap: wrap}}
.state {{font-size: 13px; font-weight: 600; padding: 4px 12px; border-radius: 999px}}
.state.idle {{background: #f5f5f4; color: {MUTED}}}
.state.running {{background: {BRAND[100]}; color: {BRAND[700]}}}
.state.done {{background: #dcfce7; color: #15803d}}
.state.error {{background: #fee2e2; color: #b91c1c}}
.stage {{color: {MUTED}; font-size: 14px; flex: 1; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap}}
.bar {{height: 12px; border-radius: 999px; background: {BRAND[50]}; border: 1px solid {BRAND[100]}; overflow: hidden}}
.bar > div {{height: 100%; border-radius: 999px; transition: width .6s;
  background: linear-gradient(90deg, {BRAND[300]}, {BRAND[500]}); box-shadow: 0 0 12px rgb(249 115 22 / .4)}}
.bar.running > div {{background-size: 28px 28px; animation: stripes 1s linear infinite;
  background-image: linear-gradient(45deg, rgb(255 255 255 / .25) 25%, transparent 25%, transparent 50%,
  rgb(255 255 255 / .25) 50%, rgb(255 255 255 / .25) 75%, transparent 75%), linear-gradient(90deg, {BRAND[300]}, {BRAND[500]})}}
@keyframes stripes {{to {{background-position: 28px 0, 0 0}}}}
.tiles {{display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px}}
.tile {{border: 1px solid {LINE}; border-radius: 14px; padding: 10px 12px; background: {WASH}}}
.tile b {{display: block; font-size: 22px; color: {INK}; font-weight: 600; line-height: 1.2}}
.tile b.hl {{color: {BRAND[600]}}}
.tile span {{font-size: 12px; color: {MUTED}}}
@media (max-width: 720px) {{.tiles {{grid-template-columns: repeat(2, 1fr)}}}}
.empty {{display: flex; align-items: center; gap: 16px; padding: 6px 4px}}
.empty img {{height: 96px}}
.empty b {{font-size: 17px; color: {INK}}}
.empty p {{margin: 2px 0 0 !important; color: {MUTED}; font-size: 14px}}

/* ---- log แบบคอนโซล */
#console textarea {{background: {INK} !important; color: {BRAND[200]} !important; font-family: var(--font-mono) !important;
  font-size: 12.5px !important; line-height: 1.5 !important; border-radius: 14px !important; border: none !important}}

/* ---- ผลลัพธ์ */
.done-banner {{display: flex; align-items: center; gap: 16px; padding: 14px 18px; border-radius: 18px;
  background: linear-gradient(120deg, {BRAND[50]}, #fff); border: 1px solid {BRAND[200]}}}
.done-banner img {{height: 92px}}
.done-banner b {{font-size: 20px; color: {INK}}}
.done-banner p {{margin: 2px 0 0 !important; color: {MUTED}}}
.metric table {{width: 100%}}
.metric td:last-child, .metric th:last-child {{text-align: right}}
.download {{border: 2px dashed {BRAND[300]} !important; border-radius: 16px !important; background: {BRAND[50]} !important}}
"""

# บังคับโหมดสว่างเสมอ (Colab โหมดมืดทำให้ gradio สลับเป็นธีมมืด — ทีมสีส้ม-ขาวจะเพี้ยน)
JS = """
() => {
  const light = () => { document.documentElement.classList.remove('dark'); document.body.classList.remove('dark'); };
  light();
  new MutationObserver(light).observe(document.body, {attributes: true, attributeFilter: ['class']});
  new MutationObserver(light).observe(document.documentElement, {attributes: true, attributeFilter: ['class']});
}
"""


def sec(n, title, note=""):
    return f"<div class='sec'><span class='n'>{n}</span>{html.escape(title)}" + (f"<small>{html.escape(note)}</small>" if note else "") + "</div>"


def hero(env):
    gpu = env.get("gpu")
    chips = [f"<span class='chip ok'>● GPU {html.escape(gpu)}</span>" if gpu else
             "<span class='chip bad'>● ไม่มี GPU — Runtime → Change runtime type → T4 GPU แล้วรัน cell ใหม่</span>"]
    for k, label in (("torch", "PyTorch"), ("esp_ppq", "ESP-PPQ"), ("ultralytics", "Ultralytics")):
        if env.get(k):
            chips.append(f"<span class='chip'>{label} {html.escape(str(env[k]))}</span>")
    return f"""
<div class='hero'>
  <img class='logo' src='{img("logo.webp")}' alt='SeRop'>
  <div class='txt'>
    <div class='eyebrow'>SEROP ESP-AI · ESP32-S3 CAM</div>
    <h1>AI <span>Trainer</span></h1>
    <p>เทรนโมเดลจำแนกภาพ / ตรวจจับวัตถุ จาก dataset ของ SEROP AI Studio แล้วได้ไฟล์ใส่บอร์ดทันที</p>
    <div class='chips'>{''.join(chips)}</div>
  </div>
  <img class='mascot' src='{img("mascot_wave.webp")}' alt=''>
</div>"""


def empty(mascot, title, text):
    return (f"<div class='empty'><img src='{img(mascot)}' alt=''><div><b>{html.escape(title)}</b>"
            f"<p>{text}</p></div></div>")


def install_card(steps, done=False, error=""):
    """การ์ดความคืบหน้าการติดตั้งใต้ cell (ก่อนหน้าต่าง gradio ขึ้น)"""
    rows = "".join(
        f"<div style='display:flex;gap:10px;align-items:center;padding:3px 0;color:{INK if s[1] else FAINT}'>"
        f"<span style='width:18px;text-align:center'>{'✅' if s[1] == 'ok' else ('⏳' if s[1] == 'run' else '•')}</span>"
        f"{html.escape(s[0])}</div>" for s in steps)
    title = ("❌ ติดตั้งไม่สำเร็จ" if error else "✅ พร้อมใช้งาน — หน้าต่างอยู่ด้านล่าง 👇" if done
             else "⏳ กำลังติดตั้ง… (ครั้งแรก ~3–5 นาที)")
    err = (f"<pre style='white-space:pre-wrap;background:#fef2f2;color:#b91c1c;padding:10px;border-radius:10px;"
           f"margin-top:8px'>{html.escape(error)}</pre>" if error else "")
    return f"""
<div style="font-family:Kanit,system-ui,sans-serif;display:flex;gap:20px;align-items:center;padding:16px 22px;
  border:1px solid {LINE};border-radius:20px;background:linear-gradient(120deg,#fff 60%,{BRAND[50]});max-width:760px">
  <img src="{img('logo.webp')}" style="height:64px">
  <div style="flex:1;font-size:14px">
    <div style="font-size:17px;font-weight:600;color:{BRAND[600]};margin-bottom:4px">{title}</div>
    {rows}{err}
  </div>
  <img src="{img('mascot_cheer.webp' if done else 'mascot_think.webp')}" style="height:90px">
</div>
<link href="https://fonts.googleapis.com/css2?family=Kanit:wght@400;600&display=swap" rel="stylesheet">"""
