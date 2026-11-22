"""
Face Access Control — Streamlit dashboard (scanner edition, dark)
Run: streamlit run app.py
Put config.toml (next to this file) in  .streamlit/config.toml  for the full theme.
"""
import html as _h
import shutil
import sqlite3
import sys
import time
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import yaml

ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR))

from src.config import ROOT
from src.gallery import Gallery
from src.pipeline import AccessPipeline, draw_overlay

st.set_page_config(
    page_title="Face Access",
    page_icon="🟣",
    layout="wide",
    initial_sidebar_state="expanded",
)

# <<UI-START>>
# ─────────────────────────────────────────────────────────────────────────────
# Design tokens + CSS — "scanner" edition, dark.
#   Indigo night surfaces, violet for what the model computes, red for
#   spoof/deny, green for granted. When access is granted the camera frame
#   lights up with white light — that is the one big motion on the page.
#   Type: Bricolage Grotesque (display) · Inter (body) · JetBrains Mono (numbers
#   the model produces: scores, fps, thresholds).
# ─────────────────────────────────────────────────────────────────────────────
CSS = """
@import url('https://fonts.googleapis.com/css2?family=BBH+Bartle&family=Bricolage+Grotesque:opsz,wght@12..96,600;12..96,800&family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500;600&display=swap');
:root{
--bg:#0b0914;--raise:#131024;--card:#181530;--hover:#231f42;--ink:#ffffff;--ink2:#b2aecd;--mute:#747094;--line:#2c284b;
--violet:#7c64ff;--violet-d:#5b3ff0;--lilac:rgba(124,100,255,.16);
--spoof:#ff5f55;--spoof-t:rgba(255,95,85,.12);--go:#3ddc97;--go-t:rgba(61,220,151,.12);
--display:'BBH Bartle','BBH Bartie','Bricolage Grotesque',sans-serif;
--body:'Inter',system-ui,-apple-system,'Segoe UI',sans-serif;
--mono:'JetBrains Mono',ui-monospace,Menlo,monospace;
--ease:cubic-bezier(.2,.8,.2,1)}

/* ── base ── */
html,body,.stApp,[data-testid="stMain"],.main{background:var(--bg)!important;color:var(--ink);color-scheme:dark;scroll-behavior:smooth!important}
[data-testid="stAppViewContainer"]{background-color:var(--bg)!important;background-image:radial-gradient(ellipse 80% 50% at 50% -10%,rgba(124,100,255,.14),transparent 70%),radial-gradient(rgba(255,255,255,.04) 1px,transparent 1px)!important;background-size:100% 100%,22px 22px!important;background-attachment:fixed!important}
.stApp,.stApp p,.stApp li,.stApp label,.stApp input,.stApp textarea,.stApp summary,.stApp button{font-family:var(--body)}
.stApp p,.stApp li,.stApp label,.stApp span{color:var(--ink)}
.stApp button p{color:inherit}
.stApp h1,.stApp h2,.stApp h3,.sec .h,.sb-title,.sub{font-family:var(--display)!important;color:var(--ink)}
.stApp a{color:var(--violet)}
[data-testid="stHeader"]{background:transparent}
[data-testid="stStatusWidget"],[data-testid="stDeployButton"],footer,#MainMenu{visibility:hidden}
.block-container{max-width:1600px;padding:1.2rem 2rem 4rem}
.stApp :focus-visible{outline:2px solid var(--violet)!important;outline-offset:2px}
[data-testid="stWidgetLabel"] p{font-weight:600;font-size:.82rem;color:var(--ink2)!important}
[data-testid="stCaptionContainer"] p,.stApp small{color:var(--mute)!important}
hr{border-color:var(--line)!important}
.mono{font-family:var(--mono)}
::selection{background:var(--violet);color:#fff}

/* ── animated auto-hiding / hover-reveal modern sidebar ── */
[data-testid="stSidebar"]{
 position:fixed!important;top:0!important;bottom:0!important;left:0!important;
 height:100vh!important;width:290px!important;min-width:290px!important;max-width:290px!important;
 z-index:999999!important;background:rgba(15,13,27,.90)!important;
 backdrop-filter:blur(28px) saturate(180%)!important;-webkit-backdrop-filter:blur(28px) saturate(180%)!important;
 border-right:1px solid rgba(255,255,255,.09)!important;
 transform:translateX(calc(-100% + 14px))!important;
 transition:transform .38s cubic-bezier(.16,1,.3,1),box-shadow .38s ease!important;
 box-shadow:none!important;overflow:visible!important
}
[data-testid="stSidebar"]>div:first-child{background:transparent!important}
[data-testid="stSidebar"]::after{
 content:"";position:absolute;top:0;right:0;width:14px;height:100%;
 background:linear-gradient(90deg,transparent,rgba(255,255,255,.12));
 border-right:2px solid rgba(255,255,255,.35);cursor:pointer;transition:all .3s ease
}
[data-testid="stSidebar"]:hover::after{
 border-color:#ffffff;background:linear-gradient(90deg,transparent,rgba(255,255,255,.25));
 box-shadow:2px 0 12px rgba(255,255,255,.5)
}
[data-testid="stSidebar"]:hover,[data-testid="stSidebar"]:focus-within{
 transform:translateX(0)!important;
 box-shadow:8px 0 45px rgba(0,0,0,.85),0 0 25px rgba(255,255,255,.12)!important
}
[data-testid="stSidebarCollapsedControl"],[data-testid="stSidebarCollapseButton"]{display:none!important}
[data-testid="stMain"],.main{margin:0 auto!important;width:100%!important;padding:0!important}

.sb-brand{padding:.6rem .2rem 1.6rem;border-bottom:1px solid rgba(255,255,255,.08);margin-bottom:1.4rem}
.sb-title{font-family:var(--display);font-size:1.35rem;font-weight:800;letter-spacing:.08em;color:#fff;text-shadow:0 0 16px rgba(255,255,255,.45);text-transform:uppercase}
.sb-sub{font-size:.72rem;letter-spacing:.12em;text-transform:uppercase;color:var(--ink2);margin-top:4px}
[data-testid="stSidebar"] [role="radiogroup"]{gap:.45rem}
[data-testid="stSidebar"] [role="radiogroup"] label{padding:.72rem 1rem!important;border-radius:12px!important;cursor:pointer;transition:all .25s var(--ease);margin:0!important;width:100%;border:1px solid rgba(255,255,255,.06);background:rgba(255,255,255,.02)}
[data-testid="stSidebar"] [role="radiogroup"] label>div:first-child:not(:has([data-testid="stMarkdownContainer"])){display:none!important}
[data-testid="stSidebar"] [role="radiogroup"] label p{font:600 .95rem/1.2 var(--body)!important;color:var(--ink2)!important;transition:all .25s ease}
[data-testid="stSidebar"] [role="radiogroup"] label:hover{background:rgba(255,255,255,.07)!important;border-color:rgba(255,255,255,.2)!important}
[data-testid="stSidebar"] [role="radiogroup"] label:hover p{color:#fff!important}

/* selected item: radiant white lighting glow */
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked){
 background:rgba(255,255,255,.16)!important;border:1px solid #ffffff!important;
 box-shadow:0 0 18px 3px rgba(255,255,255,.75),0 0 38px 8px rgba(255,255,255,.4),inset 0 0 14px rgba(255,255,255,.3)!important;
 color:#fff!important
}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p{
 color:#ffffff!important;font-weight:800!important;
 text-shadow:0 0 12px rgba(255,255,255,.95),0 0 24px rgba(255,255,255,.7)!important;
 letter-spacing:.05em!important
}
.sb-foot{margin-top:2rem;border-top:1px solid rgba(255,255,255,.08);padding:1rem;display:grid;gap:.75rem;background:rgba(255,255,255,.03);border-radius:14px;border:1px solid rgba(255,255,255,.06)}
.sb-foot div{display:flex;justify-content:space-between;align-items:baseline;font-size:.85rem;color:var(--ink2)}
.sb-foot b{font:600 .98rem/1 var(--mono);color:var(--ink)}
.sb-foot .g b{color:var(--go)}.sb-foot .d b{color:var(--spoof)}

/* ── page heads ── */
.sec{margin:.2rem 0 1.6rem;display:flex;align-items:flex-end;justify-content:space-between;gap:1.5rem;flex-wrap:wrap;padding-bottom:1.1rem;border-bottom:1px solid var(--line)}
.sec .h{font:800 clamp(1.8rem,3vw,2.3rem)/1 var(--display);letter-spacing:-.03em;color:var(--ink)}
.sec .s{max-width:380px;font-size:.9rem;line-height:1.5;color:var(--ink2)}
.sub{font:700 1.08rem/1.2 var(--display);letter-spacing:-.01em;margin:1.8rem 0 .7rem;color:var(--ink)}
.sub:first-child{margin-top:0}

/* ── home: facts row ── */
.facts{display:flex;gap:.6rem;flex-wrap:wrap;justify-content:center;margin:0 0 1rem}
.fact{display:inline-flex;align-items:center;gap:.5rem;background:var(--raise);border:1px solid var(--line);border-radius:999px;padding:.35rem .85rem;font-size:.8rem;color:var(--ink2)}
.fact b{font:600 .82rem/1 var(--mono);color:var(--ink)}
.fact b.on{color:var(--go)}.fact b.off{color:var(--mute)}

/* ── camera stage: even bigger ── */
.cam-state{display:flex;justify-content:center;margin-bottom:.9rem}
.chip{display:inline-flex;align-items:center;gap:.55rem;background:var(--raise);border:1px solid var(--line);border-radius:999px;padding:.42rem 1rem;font-weight:600;font-size:.86rem;color:var(--ink);transition:background .4s,border-color .4s,color .4s}
.chip i{position:relative;width:8px;height:8px;border-radius:50%;background:var(--mute)}
.is-live .chip{border-color:rgba(255,59,48,.4);box-shadow:0 0 14px rgba(255,59,48,.25)}
.is-live .chip i,.is-live .chip i::after{background:#ff3b30}
.is-live .chip i::after,.is-open .chip i::after{content:"";position:absolute;inset:0;border-radius:50%;animation:ping 1.4s ease-out infinite}
.is-open .chip{background:#fff;border-color:#fff;color:#0d0b17;box-shadow:0 0 22px rgba(255,255,255,.75)}
.is-open .chip i,.is-open .chip i::after{background:var(--go)}
.is-denied .chip{background:var(--spoof-t);border-color:rgba(255,59,48,.6);color:var(--spoof);box-shadow:0 0 18px rgba(255,59,48,.4)}
.is-denied .chip i{background:var(--spoof)}
@keyframes ping{to{transform:scale(2.8);opacity:0}}

[data-testid="stElementContainer"]:has([data-testid="stImage"]){display:flex!important;justify-content:center!important;align-items:center!important;width:100%!important;margin:0 auto!important}
[data-testid="stImage"]{display:flex!important;justify-content:center!important;align-items:center!important;margin:.3rem auto 1.2rem!important;width:100%!important;text-align:center!important}
[data-testid="stImage"] > div{display:flex!important;justify-content:center!important;align-items:center!important;margin:0 auto!important;width:auto!important}
[data-testid="stImage"] img{display:block!important;margin:0 auto!important;border-radius:24px;max-height:88vh;width:auto!important;max-width:100%!important;object-fit:contain;
 box-shadow:0 0 0 1px var(--line),0 50px 100px -40px rgba(0,0,0,.95);transition:box-shadow .7s var(--ease)}
/* camera stage: glow white when door is open, glow red when door is closed */
body:has(.is-open) [data-testid="stImage"] img,
.stApp:has(.is-open) [data-testid="stImage"] img,
[data-testid="stVerticalBlock"]:has(.is-open) [data-testid="stImage"] img{
 box-shadow:0 0 0 3px #ffffff,
            0 0 35px 10px rgba(255,255,255,.95),
            0 0 95px 35px rgba(255,255,255,.55),
            0 0 180px 75px rgba(255,255,255,.25)!important;
 transition:box-shadow .4s var(--ease)!important;
}

body:has(.is-live) [data-testid="stImage"] img,
.stApp:has(.is-live) [data-testid="stImage"] img,
[data-testid="stVerticalBlock"]:has(.is-live) [data-testid="stImage"] img{
 box-shadow:0 0 0 2px #ff3b30,
            0 0 28px 8px rgba(255,59,48,.70),
            0 0 75px 22px rgba(255,59,48,.40),
            0 0 150px 55px rgba(255,59,48,.20)!important;
 transition:box-shadow .4s var(--ease)!important;
}

body:has(.is-denied) [data-testid="stImage"] img,
.stApp:has(.is-denied) [data-testid="stImage"] img,
[data-testid="stVerticalBlock"]:has(.is-denied) [data-testid="stImage"] img{
 box-shadow:0 0 0 3px #ff3b30,
            0 0 45px 14px rgba(255,59,48,.95),
            0 0 110px 40px rgba(255,59,48,.65),
            0 0 180px 70px rgba(255,59,48,.35)!important;
 animation:shake .45s ease!important;
 transition:box-shadow .4s var(--ease)!important;
}
@keyframes shake{0%,100%{transform:none}20%{transform:translateX(-8px)}40%{transform:translateX(7px)}60%{transform:translateX(-4px)}80%{transform:translateX(2px)}}

.cam-off{position:relative;aspect-ratio:4/3;max-height:62vh;margin:0 auto;background:linear-gradient(180deg,var(--raise),#0f0d1c);border:1px solid var(--line);border-radius:22px;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:.5rem;color:var(--ink);font-weight:600;font-size:1rem;overflow:hidden}
.cam-off::after{content:"";position:absolute;left:0;right:0;top:0;height:30%;background:linear-gradient(180deg,transparent,rgba(124,100,255,.10),transparent);animation:sweep 4s ease-in-out infinite}
.cam-off small{font-weight:400;color:var(--mute)!important;font-size:.85rem}
.cam-off svg{width:76px;height:76px;margin-bottom:.4rem}
.cam-off svg path{fill:none;stroke:var(--violet);stroke-width:3;stroke-linecap:round;animation:idle 2.4s ease-in-out infinite;transform-origin:center;transform-box:view-box}
@keyframes idle{50%{transform:scale(.88);opacity:.5}}
@keyframes sweep{0%{transform:translateY(-100%)}100%{transform:translateY(340%)}}

.readout{display:grid;grid-template-columns:repeat(3,1fr);max-width:540px;margin:.6rem auto 1rem!important;background:var(--raise);border:1px solid var(--line);border-radius:14px;overflow:hidden}
.readout div{padding:.75rem .5rem;text-align:center;border-right:1px solid var(--line)}
.readout div:last-child{border-right:0}
.readout b{display:block;font:600 1.15rem/1.1 var(--mono);color:var(--ink);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.readout span{font-size:.72rem;color:var(--mute)!important}

/* pipeline strip (a real sequence) */
.pipe{position:relative;display:grid;grid-template-columns:repeat(8,1fr);gap:.45rem;margin:1.6rem 0 1rem;padding-top:14px}
.pipe::before{content:"";position:absolute;left:2%;right:2%;top:4px;height:1px;background:var(--line)}
.pipe::after{content:"";position:absolute;top:0;left:2%;width:9px;height:9px;border-radius:50%;background:var(--violet);box-shadow:0 0 12px 2px rgba(124,100,255,.7);animation:travel 5s 1s linear infinite;opacity:0}
@keyframes travel{0%{left:2%;opacity:0}5%{opacity:1}92%{opacity:1}100%{left:97%;opacity:0}}
.step{background:var(--raise);border:1px solid var(--line);border-radius:12px;padding:.65rem .4rem;text-align:center;font-size:.7rem;line-height:1.35;color:var(--ink2)}
.step b{display:block;font:600 .8rem/1.2 var(--body);color:var(--ink);margin-bottom:.2rem}
.step span{color:var(--ink2)!important}
.step.lv{border-color:rgba(255,95,85,.4);background:var(--spoof-t)}
.step.em{border-color:rgba(124,100,255,.5);background:var(--lilac)}
.step.dr{border-color:rgba(61,220,151,.4);background:var(--go-t)}
@media(max-width:900px){.pipe{grid-template-columns:repeat(4,1fr)}.pipe::before,.pipe::after{display:none}}
@media(max-width:520px){.pipe{grid-template-columns:repeat(2,1fr)}.block-container{padding:1.4rem 1rem 4rem}}

/* ── widgets ── */
.stButton button,.stFormSubmitButton button,.stDownloadButton button{border-radius:10px;border:1px solid var(--line);background:var(--card);color:var(--ink);font-weight:600;padding:.38rem 1rem;min-height:36px;font-size:.86rem;transition:transform .15s var(--ease),background .15s,border-color .15s}
.stButton button:hover,.stFormSubmitButton button:hover,.stDownloadButton button:hover{background:var(--hover);border-color:var(--mute);color:#fff}
.stButton button:active,.stFormSubmitButton button:active{transform:scale(.97)}
.stButton button:disabled,.stFormSubmitButton button:disabled{opacity:.35}
button[kind="primary"],button[kind="primaryFormSubmit"],button[data-testid="baseButton-primary"],button[data-testid="baseButton-primaryFormSubmit"],button[data-testid="stBaseButton-primary"],button[data-testid="stBaseButton-primaryFormSubmit"]{background:var(--violet)!important;border-color:var(--violet)!important;color:#fff!important;box-shadow:0 10px 30px -12px rgba(124,100,255,.9)}
button[kind="primary"]:hover,button[kind="primaryFormSubmit"]:hover,button[data-testid="baseButton-primary"]:hover,button[data-testid="stBaseButton-primary"]:hover{background:var(--violet-d)!important;border-color:var(--violet-d)!important}
[data-baseweb="input"],[data-baseweb="select"]>div,[data-baseweb="textarea"]{background:var(--raise)!important;border:1px solid var(--line)!important;border-radius:10px!important;transition:border-color .15s}
[data-baseweb="input"]:focus-within,[data-baseweb="select"]>div:focus-within{border-color:var(--violet)!important}
[data-baseweb="base-input"],[data-baseweb="input"] input{background:transparent!important}
[data-testid="stNumberInput"] button{background:var(--raise)!important;border:0!important;color:var(--ink2)!important}
[data-baseweb="tag"]{background:var(--lilac)!important}
[data-baseweb="tag"] span{color:#cfc5ff!important}
[data-baseweb="popover"] ul,[data-baseweb="menu"]{background:var(--card)!important}
.stApp input,.stApp textarea{color:var(--ink)!important}
[data-testid="stSlider"] [role="slider"]{background:var(--violet)!important;box-shadow:0 0 0 5px rgba(124,100,255,.18)}
[data-testid="stSliderThumbValue"],[data-testid="stThumbValue"]{color:var(--violet)!important;font-family:var(--mono);font-weight:600}
[data-testid="stExpander"]{max-width:850px;margin:1rem auto!important}
[data-testid="stExpander"] details,[data-testid="stForm"]{border:1px solid var(--line)!important;border-radius:16px!important;background:var(--raise)!important}
[data-testid="stExpander"] summary{padding:.9rem 1.1rem!important}
[data-testid="stExpander"] summary:hover{background:var(--hover);border-radius:16px}
[data-testid="stExpander"] summary p{font:600 .95rem/1.2 var(--body)}
[data-testid="stForm"]{padding:1.5rem}
[data-testid="stAlert"]{border-radius:12px!important;background:var(--raise)!important;border:1px solid var(--line)!important}
[data-testid="stDataFrame"]{border:1px solid var(--line);border-radius:14px;overflow:hidden}
[data-testid="stProgress"] div[role="progressbar"] div{background:var(--violet)!important}
[data-baseweb="tab-list"]{gap:.3rem;border-bottom:0;background:var(--raise);border:1px solid var(--line);padding:4px;border-radius:12px;width:fit-content}
button[data-baseweb="tab"]{background:transparent!important;padding:.42rem 1rem!important;border-radius:8px;transition:background .2s var(--ease)}
button[data-baseweb="tab"] p{font-weight:600;font-size:.88rem;color:var(--ink2)!important}
button[data-baseweb="tab"][aria-selected="true"]{background:var(--hover)!important}
button[data-baseweb="tab"][aria-selected="true"] p{color:#fff!important}
[data-baseweb="tab-highlight"],[data-baseweb="tab-border"]{display:none}

/* ── stats ── */
.stats{display:grid;grid-template-columns:repeat(4,1fr);background:var(--raise);border:1px solid var(--line);border-radius:16px;margin:0 0 1.8rem;overflow:hidden}
.stats.n3{grid-template-columns:repeat(3,1fr)}
.stat{padding:1.2rem 1.3rem 1.05rem;border-right:1px solid var(--line)}
.stat:last-child{border-right:0}
.stat b{display:block;font:600 clamp(1.8rem,3vw,2.4rem)/1 var(--mono);letter-spacing:-.03em;color:var(--ink)}
.stat span{display:block;margin-top:.55rem;font-size:.82rem;color:var(--ink2)!important}
.stat.g b{color:var(--go)}.stat.d b{color:var(--spoof)}.stat.v b{color:var(--violet)}
@media(max-width:700px){.stats,.stats.n3{grid-template-columns:repeat(2,1fr)}.stat:nth-child(2){border-right:0}.stat:nth-child(-n+2){border-bottom:1px solid var(--line)}}

/* ── people ── */
.pcard{background:var(--raise);border:1px solid var(--line);border-radius:16px;padding:1.3rem 1rem 1.1rem;text-align:center;margin-bottom:.5rem;transition:border-color .2s,transform .2s var(--ease)}
.pcard:hover{border-color:rgba(124,100,255,.6);transform:translateY(-2px)}
.pav{position:relative;width:60px;height:60px;border-radius:50%;background:var(--lilac);color:#cfc5ff;display:grid;place-items:center;margin:0 auto .8rem;font:800 1.45rem/1 var(--display)}
.pav::after{content:"";position:absolute;inset:-6px;border-radius:50%;border:1px dashed rgba(124,100,255,.6)}
.pcard:hover .pav::after{animation:spin 6s linear infinite}
@keyframes spin{to{transform:rotate(360deg)}}
.pname{font:600 1rem/1.2 var(--body);word-break:break-word;color:var(--ink)}
.pill{display:inline-flex;align-items:center;gap:.55rem;background:var(--raise);border:1px solid var(--line);border-radius:999px;padding:.35rem .95rem;font-weight:600;font-size:.84rem;margin-bottom:.8rem}
.pill i{position:relative;width:8px;height:8px;border-radius:50%;background:var(--spoof)}
.pill i::after{content:"";position:absolute;inset:0;border-radius:50%;background:var(--spoof);animation:ping 1.4s ease-out infinite}

/* streamlit iframe used only to scroll the page */
[data-testid="stElementContainer"]:has(iframe[height="0"]),.element-container:has(iframe[height="0"]){position:absolute;width:1px;height:1px;overflow:hidden;opacity:0;pointer-events:none}
@media(prefers-reduced-motion:reduce){*,*::before,*::after{animation-duration:.001ms!important;animation-iteration-count:1!important;animation-delay:0s!important;transition:none!important}.pipe::after,.cam-off::after{display:none}}
"""

BRAND_SVG = (
    '<svg width="34" height="34" viewBox="0 0 36 36" aria-hidden="true">'
    '<rect width="36" height="36" rx="10" fill="#7c64ff"/>'
    '<path d="M9 14V9h5M22 9h5v5M27 22v5h-5M14 27H9v-5" fill="none" stroke="#fff" stroke-width="2.2" stroke-linecap="round"/>'
    '<circle cx="18" cy="18" r="3.4" fill="#fff"/></svg>'
)


def flat(s: str) -> str:
    """Strip indentation and blank lines so Markdown never turns HTML into a code block."""
    return "\n".join(l.strip() for l in s.strip().splitlines() if l.strip())


def facts_html(n_faces: int, cfg: dict) -> str:
    live = bool(cfg.get("liveness", {}).get("enabled", False))
    thr = float(cfg["matching"]["threshold"])
    return flat(f"""
    <div class="facts">
    <span class="fact">Enrolled <b>{n_faces}</b></span>
    <span class="fact">Match threshold <b>{thr:.2f}</b></span>
    <span class="fact">Liveness <b class="{'on' if live else 'off'}">{'on' if live else 'off'}</b></span>
    </div>""")


def pipeline_html(cfg: dict) -> str:
    live = cfg.get("liveness", {})
    steps = [
        ("", "Webcam", f"{cfg['camera']['width']}×{cfg['camera']['height']}"),
        ("", "Detect", "box + 5 points"),
        ("lv", "Liveness", f"P(live) ≥ {float(live.get('threshold', .5)):.2f}" if live.get("enabled") else "off"),
        ("", "Align", "112 × 112"),
        ("em", "Embed", "512-d vector"),
        ("", "Match", f"cosine ≥ {float(cfg['matching']['threshold']):.2f}"),
        ("", "Vote", f"{cfg['decision']['min_votes']} of {cfg['decision']['window']}"),
        ("dr", "Door", f"open {cfg['door']['open_seconds']} s"),
    ]
    cells = "".join(
        f'<div class="step {c}"><b>{t}</b><span class="mono">{_h.escape(d)}</span></div>' for c, t, d in steps
    )
    return flat(f'<div class="pipe" aria-label="Recognition pipeline">{cells}</div>')


def cam_state_html(state: str = "idle", name: str = "") -> str:
    """Status chip above the camera. Its class also drives the camera glow (see CSS)."""
    who = _h.escape(name or "")
    label = {
        "idle": "Camera off",
        "live": "Scanning · Door closed",
        "open": f"Door open · Welcome {who}" if who else "Door open · Access granted",
        "denied": "Access denied · Door closed",
    }[state]
    return flat(f'<div class="cam-state is-{state}" role="status" aria-live="polite"><span class="chip"><i></i>{label}</span></div>')


def cam_off_html() -> str:
    return flat("""
    <div class="cam-off">
    <svg viewBox="0 0 84 84" aria-hidden="true"><path d="M8 28V8h20M56 8h20v20M76 56v20H56M28 76H8V56"/></svg>
    Camera is off<small>Press Start camera to begin.</small>
    </div>""")


def readout_html(fps: float, name: str, score: float) -> str:
    return flat(f"""
    <div class="readout">
    <div><b>{fps:.0f}</b><span>fps</span></div>
    <div><b>{_h.escape(name)}</b><span>person</span></div>
    <div><b>{score:.2f}</b><span>match score</span></div>
    </div>""")


def stats_html(items) -> str:
    """items: (value, label) or (value, label, tone) where tone is g / d / v."""
    cells = "".join(
        f"<div class='stat {it[2] if len(it) > 2 else ''}'><b>{it[0]}</b><span>{it[1]}</span></div>" for it in items
    )
    return flat(f"<div class='stats n{len(items)}'>{cells}</div>")


def person_html(name: str) -> str:
    n = _h.escape(name)
    initials = "".join(p[:1] for p in name.split()[:2]).upper() or "?"
    return flat(f"""
    <div class="pcard"><div class="pav">{_h.escape(initials)}</div><div class="pname">{n}</div></div>""")


def head_html(title: str, blurb: str, first: bool = True) -> str:
    return flat(f'<div class="sec"><div class="h">{title}</div><div class="s">{blurb}</div></div>')
# <<UI-END>>

st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)


def md(s: str):
    st.markdown(flat(s), unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Data helpers
# ─────────────────────────────────────────────────────────────────────────────
CFG_PATH = ROOT / "config.yaml"


def fresh_cfg():
    with open(CFG_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)


def gal_path(cfg):  return ROOT / cfg["paths"]["gallery"]
def log_path(cfg):  return ROOT / cfg["paths"]["log_db"]
def load_gal(cfg):  return Gallery.load(gal_path(cfg))


@st.cache_resource
def load_engine(model_name: str, use_gpu: bool, recognizer: str = ""):
    from src.face_engine import FaceEngine
    return FaceEngine(fresh_cfg())


def read_events(cfg, limit: int = 500) -> pd.DataFrame:
    p = log_path(cfg)
    if not p.exists():
        return pd.DataFrame(columns=["ts", "event", "name", "score", "note"])
    con = sqlite3.connect(str(p))
    df = pd.read_sql(
        f"SELECT ts, event, name, score, note FROM events ORDER BY ts DESC LIMIT {int(limit)}", con
    )
    con.close()
    return df


def today_stats(df: pd.DataFrame):
    t = df[df["ts"].str.startswith(time.strftime("%Y-%m-%d"))]
    return int((t["event"] == "GRANTED").sum()), int((t["event"] == "DENIED").sum())


def show_image(ph, arr):
    """st.image width argument differs between Streamlit versions — find the one that works once."""
    modes = ({"width": "stretch"}, {"use_container_width": True}, {"use_column_width": True})
    i = st.session_state.get("_img_mode", 0)
    while i < len(modes):
        try:
            ph.image(arr, **modes[i])
            st.session_state["_img_mode"] = i
            return
        except Exception:
            i += 1
    ph.image(arr)


def _set_live(on: bool):
    st.session_state.live_on = on


def _draw_enroll(frame, faces, n_cap, left, dur):
    out = frame.copy()
    good = len(faces) == 1 and faces[0].det_score >= 0.70
    for f in faces:
        x1, y1, x2, y2 = f.bbox.astype(int)
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 220, 80) if good else (60, 100, 220), 2)
    bar_w = out.shape[1]
    filled = int(bar_w * max(0, left / dur))
    cv2.rectangle(out, (0, 0), (bar_w, 7), (30, 30, 30), -1)
    cv2.rectangle(out, (0, 0), (filled, 7), (0, 180, 80), -1)
    hint = f"Captures: {n_cap}" if good else ("1 face required" if len(faces) != 1 else "Low quality")
    cv2.putText(out, hint, (10, 36), cv2.FONT_HERSHEY_SIMPLEX, .65, (230, 230, 230), 2)
    cv2.putText(out, f"{left:.1f}s", (bar_w - 80, 36), cv2.FONT_HERSHEY_SIMPLEX, .7, (88, 166, 255), 2)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────
NAV = ["Home", "Gallery", "Dashboard", "Settings"]
cfg = fresh_cfg()
gallery = load_gal(cfg)
st.session_state.setdefault("nav_radio", "Home")
st.session_state.setdefault("live_on", True)

with st.sidebar:
    md('<div class="sb-brand"><div class="sb-title">FACE ACCESS</div><div class="sb-sub">AI Access Control</div></div>')
    page = st.radio("Navigate", NAV, key="nav_radio", label_visibility="collapsed")
    df_all = read_events(cfg)
    g_today, d_today = today_stats(df_all)
    md(f'<div class="sb-foot"><div>Enrolled<b>{len(gallery)}</b></div><div class="g">Granted today<b>{g_today}</b></div><div class="d">Denied today<b>{d_today}</b></div></div>')

if page != "Home":
    st.session_state.live_on = False  # leaving Home always turns the camera off
    st.session_state._was_away = True
elif st.session_state.get("_was_away"):
    st.session_state.live_on = True
    st.session_state._was_away = False


# ═════════════════════════════════════════════════════════════════════════════
# HOME — the camera, centre stage. The frame lights up white when access is granted.
# ═════════════════════════════════════════════════════════════════════════════
def live_section():
    stage = st.container()
    with stage:
        md(facts_html(len(gallery), cfg))
        state_ph = st.empty()
        frame_ph = st.empty()
        if len(gallery) == 0:
            st.info("The database is empty. Add at least one face in Gallery, then start the camera.")
            return
        _b1, bc1, bc2, _b2 = st.columns([2.8, 1.2, 1.2, 2.8])
        bc1.button("Start camera", type="primary", key="live_start", on_click=_set_live, args=(True,),
                   disabled=st.session_state.live_on, use_container_width=True)
        bc2.button("Stop", key="live_stop", on_click=_set_live, args=(False,),
                   disabled=not st.session_state.live_on, use_container_width=True)
        read_ph = st.empty()
        with st.expander("Camera settings"):
            s1, s2, s3 = st.columns(3)
            cam_idx = s1.number_input("Camera index", 0, 10, int(cfg["camera"]["index"]), key="live_cam")
            threshold = s2.slider("Similarity threshold", 0.10, 0.90, float(cfg["matching"]["threshold"]), 0.01, key="live_thr")
            proc_every = s3.slider("Process every N frames", 1, 10, int(cfg["runtime"]["process_every"]), key="live_pe")

    if not st.session_state.live_on:
        return

    cfg["camera"]["index"] = int(cam_idx)
    cfg["matching"]["threshold"] = float(threshold)
    cfg["runtime"]["process_every"] = int(proc_every)

    try:
        pipe = AccessPipeline(cfg)
    except Exception as e:
        st.error(f"Pipeline error: {e}")
        st.session_state.live_on = False
        return

    cap = cv2.VideoCapture(int(cam_idx))
    if not cap.isOpened():
        st.error(f"Cannot open camera {int(cam_idx)}. Check the camera index in Camera settings.")
        st.session_state.live_on = False
        return

    fps, t_prev, n = 0.0, time.perf_counter(), 0
    last_res, granted_name, denied_until = None, "", 0.0
    initial_state = ("open", "") if pipe.door.is_open else ("live", "")
    state_ph.markdown(cam_state_html(*initial_state), unsafe_allow_html=True)
    last_state = initial_state
    try:
        while st.session_state.live_on:
            ok, frame = cap.read()
            if not ok:
                break
            if n % int(proc_every) == 0:
                last_res = pipe.process(frame)
                ev = getattr(last_res, "event", None)
                if ev == "GRANTED":
                    granted_name = getattr(last_res, "name", "") or granted_name
                elif ev == "DENIED":
                    denied_until = time.time() + 2.2

            annotated = draw_overlay(frame, last_res, pipe.door.is_open, fps)
            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-6)
            t_prev, n = now, n + 1
            show_image(frame_ph, cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))

            # the status chip only re-renders when the state changes, so the glow transition plays once
            if pipe.door.is_open:
                state = ("open", granted_name)
            elif time.time() < denied_until:
                state = ("denied", "")
            else:
                state = ("live", "")
            if state != last_state:
                state_ph.markdown(cam_state_html(*state), unsafe_allow_html=True)
                last_state = state

            if n % 6 == 0:
                who = (getattr(last_res, "name", None) or "unknown") if last_res else "none"
                score = float(getattr(last_res, "score", 0) or 0) if last_res else 0.0
                read_ph.markdown(readout_html(fps, who, score), unsafe_allow_html=True)
            time.sleep(0.01)
    finally:
        cap.release()
        cv2.destroyAllWindows()
        try:
            pipe.audit.close()
        except Exception:
            pass

    st.session_state.live_on = False
    state_ph.empty()
    frame_ph.empty()
    read_ph.empty()


# ─────────────────────────────────────────────────────────────────────────────
# Page transitions: directional scrolling animation & smooth scroll to top
# ─────────────────────────────────────────────────────────────────────────────
last_page = st.session_state.get("last_page", "Home")
page_switched = page != last_page
if page_switched:
    prev_idx = NAV.index(last_page) if last_page in NAV else 0
    curr_idx = NAV.index(page) if page in NAV else 0
    st.session_state.scroll_dir = "down" if curr_idx >= prev_idx else "up"
    st.session_state.last_page = page
    st.session_state.page_anim_count = st.session_state.get("page_anim_count", 0) + 1

scroll_dir = st.session_state.get("scroll_dir", "down")
anim_count = st.session_state.get("page_anim_count", 0)
anim_name = f"page_scroll_{anim_count}"
start_y = 45 if scroll_dir == "down" else -45

st.markdown(
    f"""<style>
    @keyframes {anim_name} {{
        0% {{
            opacity: 0;
            transform: translateY({start_y}px);
        }}
        100% {{
            opacity: 1;
            transform: translateY(0);
        }}
    }}
    [data-testid="stMainBlockContainer"],
    .main .block-container {{
        animation: {anim_name} 0.42s cubic-bezier(0.16, 1, 0.3, 1) both !important;
    }}
    </style>""",
    unsafe_allow_html=True,
)

if page_switched:
    components.html(
        """
        <script>
        try {
            const pdoc = window.parent.document;
            const mainEl = pdoc.querySelector('[data-testid="stMain"]') || pdoc.querySelector('.main') || window.parent;
            mainEl.scrollTo({ top: 0, behavior: 'smooth' });
            window.parent.scrollTo({ top: 0, behavior: 'smooth' });
        } catch (e) {}
        </script>
        """,
        height=0,
    )


if page == "Home":
    md(head_html("Live access", "Look at the camera. Access is granted when your face is enrolled and passes the liveness check."))
    live_section()


# ═════════════════════════════════════════════════════════════════════════════
# GALLERY
# ═════════════════════════════════════════════════════════════════════════════
elif page == "Gallery":
    md(head_html("Gallery", "Everyone the door will open for."))

    with st.expander("Add a new face", expanded=len(gallery) == 0):
        st.write(
            "Enter a name, pick a duration and press **Start recording**. The webcam opens — "
            "turn your head a little and change expression. A frame is saved every 0.5 s while one clear face is visible."
        )
        c1, c2, c3 = st.columns([3, 2, 1])
        enroll_name = c1.text_input("Full name", placeholder="e.g. Ahmed Benali", key="enroll_name")
        enroll_dur = c2.slider("Duration (seconds)", 5, 60, 20, key="enroll_dur")
        enroll_cam = c3.number_input("Camera", 0, 10, int(cfg["camera"]["index"]), key="enroll_cam")

        st.session_state.setdefault("enroll_running", False)
        bc1, bc2 = st.columns(2)
        start_enroll = bc1.button("Start recording", type="primary", disabled=not enroll_name.strip())
        cancel_enroll = bc2.button("Cancel", disabled=not st.session_state.enroll_running)

        if cancel_enroll:
            st.session_state.enroll_running = False
        if start_enroll and enroll_name.strip():
            st.session_state.enroll_running = True

        if st.session_state.enroll_running:
            md('<div class="pill"><i></i>Recording. Look at the camera and vary your head angle.</div>')
            prog = st.progress(0.0)
            st_txt = st.empty()
            fr_ph = st.empty()

            engine = load_engine(cfg["model"]["name"], cfg["model"]["use_gpu"], cfg["model"].get("recognizer", ""))
            cap = cv2.VideoCapture(int(enroll_cam))
            if not cap.isOpened():
                st.error(f"Cannot open camera {int(enroll_cam)}.")
                st.session_state.enroll_running = False
                st.stop()

            embeddings, last_cap = [], 0.0
            t0 = time.time()
            try:
                while True:
                    elapsed = time.time() - t0
                    left = enroll_dur - elapsed
                    if left <= 0 or not st.session_state.enroll_running:
                        break
                    ok, frame = cap.read()
                    if not ok:
                        break
                    faces = engine.analyze(frame)
                    good = len(faces) == 1 and faces[0].det_score >= 0.70
                    if good and (time.time() - last_cap) >= 0.5:
                        embeddings.append(faces[0].embedding)
                        last_cap = time.time()
                    show_image(fr_ph, cv2.cvtColor(_draw_enroll(frame, faces, len(embeddings), left, enroll_dur), cv2.COLOR_BGR2RGB))
                    prog.progress(min(elapsed / enroll_dur, 1.0))
                    st_txt.markdown(f"**{len(embeddings)}** frames captured, {left:.1f} s left")
                    time.sleep(0.03)
            finally:
                cap.release()
                cv2.destroyAllWindows()

            fr_ph.empty()
            prog.progress(1.0)
            st.session_state.enroll_running = False

            if not embeddings:
                st.error("No face detected. Try again with better light or move closer.")
            else:
                g = load_gal(cfg)
                g.add(enroll_name.strip(), embeddings)
                g.save(gal_path(cfg))
                st.success(f"{enroll_name.strip()} is in the database ({len(embeddings)} captures).")
                st.balloons()
                time.sleep(1)
                st.rerun()

    gallery = load_gal(cfg)
    if len(gallery) == 0:
        st.info("Nobody is enrolled yet. Use the form above to add the first face.")
    else:
        md(f'<div class="sub">{len(gallery)} enrolled</div>')
        COLS = 4
        for row_names in [gallery.names[i:i + COLS] for i in range(0, len(gallery.names), COLS)]:
            cols = st.columns(COLS)
            for col, name in zip(cols, row_names):
                with col:
                    md(person_html(name))
                    if st.button("Remove", key=f"del_{name}"):
                        g = load_gal(cfg)
                        g.remove(name)
                        g.save(gal_path(cfg))
                        st.success(f"{name} removed.")
                        st.rerun()


# ═════════════════════════════════════════════════════════════════════════════
# DASHBOARD (overview + audit log)
# ═════════════════════════════════════════════════════════════════════════════
elif page == "Dashboard":
    md(head_html("Dashboard", "Who came to the door, and what happened."))

    df = read_events(cfg, 1000)
    g_today, d_today = today_stats(df)
    md(stats_html([
        (len(gallery), "faces enrolled"),
        (g_today, "granted today", "g"),
        (d_today, "denied today", "d"),
        ("on" if len(gallery) > 0 else "idle", "system", "v"),
    ]))

    tab_recent, tab_audit = st.tabs(["Recent activity", "Audit log"])

    with tab_recent:
        if df.empty:
            st.info("No events yet. Start the camera on Home to begin logging.")
        else:
            c = df.copy()
            c["day"] = c["ts"].str[:10]
            c["granted"] = (c["event"] == "GRANTED").astype(int)
            c["denied"] = (c["event"] == "DENIED").astype(int)
            daily = c.groupby("day")[["granted", "denied"]].sum().sort_index().tail(14)
            if len(daily) >= 1:
                st.bar_chart(daily, color=["#ff5f55", "#3ddc97"])  # series sorted: denied, granted
            d = df.head(30).copy()
            d["score"] = d["score"].apply(lambda x: f"{float(x):.3f}")
            st.dataframe(d.reset_index(drop=True), height=300)

    with tab_audit:
        if df.empty:
            st.info("The audit log is empty.")
        else:
            fc1, fc2, fc3 = st.columns(3)
            ev_filter = fc1.multiselect("Event", ["GRANTED", "DENIED"], default=["GRANTED", "DENIED"])
            name_filter = fc2.multiselect("Person", sorted(df["name"].dropna().unique().tolist()))
            date_filter = fc3.text_input("Date (YYYY-MM-DD)", placeholder=time.strftime("%Y-%m-%d"))

            flt = df[df["event"].isin(ev_filter)]
            if name_filter:
                flt = flt[flt["name"].isin(name_filter)]
            if date_filter.strip():
                flt = flt[flt["ts"].str.startswith(date_filter.strip())]

            md(stats_html([
                (len(flt), "events"),
                (int((flt["event"] == "GRANTED").sum()), "granted", "g"),
                (int((flt["event"] == "DENIED").sum()), "denied", "d"),
            ]))
            d = flt.copy()
            d["score"] = d["score"].apply(lambda x: f"{float(x):.3f}")
            st.dataframe(d.reset_index(drop=True), height=380)
            st.download_button("Export CSV", flt.to_csv(index=False).encode("utf-8"),
                               file_name="audit_log.csv", mime="text/csv")


# ═════════════════════════════════════════════════════════════════════════════
# SETTINGS
# ═════════════════════════════════════════════════════════════════════════════
elif page == "Settings":
    md(head_html("Settings", "Tune the camera, the model and the door. Saved to config.yaml."))

    with st.form("settings_form"):
        md('<div class="sub">Camera</div>')
        c1, c2, c3 = st.columns(3)
        s_cam_idx = c1.number_input("Camera index", 0, 10, cfg["camera"]["index"])
        s_cam_w = c2.number_input("Width (px)", 320, 1920, cfg["camera"]["width"], step=16)
        s_cam_h = c3.number_input("Height (px)", 240, 1080, cfg["camera"]["height"], step=16)

        md('<div class="sub">Model</div>')
        c4, c5, c6 = st.columns(3)
        s_model = c4.selectbox("Model", ["buffalo_s", "buffalo_l"], index=0 if cfg["model"]["name"] == "buffalo_s" else 1)
        s_gpu = c5.checkbox("Use GPU (onnxruntime-gpu + CUDA)", value=bool(cfg["model"]["use_gpu"]))
        s_det = c6.select_slider("Det. input size", [160, 320, 640], value=cfg["model"]["det_size"][0])

        _rec_dir = ROOT / "models" / "recognition"
        _rec_dir.mkdir(parents=True, exist_ok=True)
        _rec_files = sorted(p.name for p in _rec_dir.glob("*.onnx"))
        _DEFAULT_LABEL = "Default (buffalo_s built-in)"
        _rec_options = [_DEFAULT_LABEL] + _rec_files
        _cur_rec = cfg["model"].get("recognizer", "")
        _cur_name = Path(_cur_rec).name if _cur_rec else ""
        s_rec_choice = st.selectbox(
            "Recognizer model", _rec_options,
            index=_rec_options.index(_cur_name) if _cur_name in _rec_options else 0,
            help="ONNX files found in models/recognition/. 'Default' uses the buffalo_s built-in recognizer.",
        )
        s_rec = "" if s_rec_choice == _DEFAULT_LABEL else f"models/recognition/{s_rec_choice}"
        if not _rec_files:
            st.caption("No .onnx files found in models/recognition/. Drop your model there and refresh.")

        md('<div class="sub">Matching and voting</div>')
        c7, c8, c9 = st.columns(3)
        s_thr = c7.slider("Similarity threshold", 0.10, 0.90, float(cfg["matching"]["threshold"]), 0.01)
        s_win = c8.slider("Vote window (frames)", 1, 20, cfg["decision"]["window"])
        s_votes = c9.slider("Min votes to decide", 1, s_win, min(cfg["decision"]["min_votes"], s_win))

        c10, c11, c12 = st.columns(3)
        s_cool = c10.slider("Cooldown (s)", 1, 60, cfg["decision"]["cooldown_s"])
        s_door = c11.slider("Door open duration (s)", 1, 30, cfg["door"]["open_seconds"])
        s_every = c12.slider("Process every N frames", 1, 10, cfg["runtime"]["process_every"])
        s_ntpl = st.slider("Enrollment templates per person", 1, 30, cfg["enroll"]["n_templates"])

        md('<div class="sub">Liveness and anti-spoofing</div>')
        s_liveness = st.checkbox(
            "Enable liveness check (needs antispoof.onnx in models/liveness/)",
            value=bool(cfg.get("liveness", {}).get("enabled", False)),
            help="Faces that fail the liveness model are rejected even if they match an enrolled person.",
        )
        s_live_thr = st.slider(
            "Liveness threshold (P(live) must exceed this)", 0.1, 0.99,
            float(cfg.get("liveness", {}).get("threshold", 0.5)), 0.01, disabled=not s_liveness,
        )
        saved = st.form_submit_button("Save settings", type="primary")

    if saved:
        live_model_file = ROOT / cfg.get("liveness", {}).get("model", "models/liveness/antispoof.onnx")
        actual_liveness = bool(s_liveness)
        if actual_liveness and not live_model_file.exists():
            st.warning(
                f"Model '{live_model_file.name}' was not found in models/liveness/, so liveness was switched off "
                "to keep the pipeline running. Train the model (notebooks/liveness_training.ipynb), "
                "place it in models/liveness/ and enable liveness again."
            )
            actual_liveness = False

        new = {
            "camera": {"index": int(s_cam_idx), "width": int(s_cam_w), "height": int(s_cam_h)},
            "model": {"name": s_model, "det_size": [s_det, s_det], "use_gpu": bool(s_gpu), "recognizer": s_rec},
            "matching": {"threshold": float(s_thr)},
            "decision": {"window": int(s_win), "min_votes": int(s_votes), "cooldown_s": int(s_cool)},
            "door": {"open_seconds": int(s_door)},
            "runtime": {"process_every": int(s_every)},
            "enroll": {"n_templates": int(s_ntpl)},
            "liveness": {
                "enabled": actual_liveness,
                "model": cfg.get("liveness", {}).get("model", "models/liveness/antispoof.onnx"),
                "threshold": float(s_live_thr),
                "size": cfg.get("liveness", {}).get("size", 128),
                "crop_scale": cfg.get("liveness", {}).get("crop_scale", 2.0),
            },
            "paths": cfg["paths"],
        }
        with open(CFG_PATH, "w", encoding="utf-8") as f:
            yaml.dump(new, f, default_flow_style=False, allow_unicode=True, sort_keys=False)
        st.cache_resource.clear()

        old_rec = cfg["model"].get("recognizer", "")
        if s_rec != old_rec:
            gal_file = ROOT / cfg["paths"]["gallery"]
            if gal_file.exists():
                backup = gal_file.with_suffix(f".bak_{int(time.time())}.npz")
                shutil.copy2(gal_file, backup)
                gal_file.unlink()
                st.warning(
                    f"Recognizer changed, so the gallery was cleared. Embeddings from "
                    f"{Path(old_rec).name or 'the buffalo_s default'} do not work with "
                    f"{Path(s_rec).name or 'the buffalo_s default'}. A backup was saved as {backup.name}. "
                    "Please enroll everyone again in the Gallery."
                )
            else:
                st.info("Recognizer changed. There was no gallery to clear.")
        else:
            st.success("Settings saved. Reload the page to apply model changes.")