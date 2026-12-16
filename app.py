"""SnareScan: Streamlit demo for the fine-tuned DistilBERT phishing email classifier."""
import html
import io
import json
import random
import re
from pathlib import Path

import pandas as pd
import streamlit as st
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_ID = "Grin01011010/snarescan-model"
MAX_LENGTH = 512

st.set_page_config(page_title="SnareScan", layout="wide")

# ---------------------------------------------------------------- styling
# Theme: periwinkle-to-cyan gradient, frosted panels, white condensed headlines.
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Oswald:wght@500;600;700&family=Barlow:wght@400;500;600&display=swap');
:root {
  --ink:#EEF2F9; --muted:rgba(238,242,249,.74); --navy:#222A66;
  --glass:rgba(22,28,90,.42); --glass-2:rgba(255,255,255,.10); --line:rgba(238,242,249,.22);
  --phish:#F0A0B2; --safe:#92D9BC; --track:rgba(238,242,249,.20);
  --accent:#8FC6DC; --pink:#D99AB8; --yellow:#DDC57A;
  /* main button: change these two to recolor "Check email" */
  --btn-bg:#D8DFF2; --btn-bg-hover:#C6CFE8; --btn-text:#3A2C8C;
}

/* page background: gradient plus two large translucent circles */
.stApp { background: linear-gradient(135deg,#7B72BF 0%,#5662B0 38%,#3E7DAE 72%,#3D95AB 100%) fixed; color: var(--ink); }
.stApp::before, .stApp::after { content:""; position: fixed; border-radius: 50%; pointer-events: none; z-index: 0; }
.stApp::before { width: 62vmin; height: 62vmin; left: -14vmin; top: -10vmin; background: rgba(255,255,255,.07); }
.stApp::after  { width: 70vmin; height: 70vmin; right: -22vmin; bottom: -30vmin; background: rgba(110,190,210,.16); }
[data-testid="stAppViewContainer"], [data-testid="stHeader"] { background: transparent; }
[data-testid="stMain"], .block-container { position: relative; z-index: 1; }

.stApp, .stApp p, .stApp label, .stApp input, .stApp textarea, .stApp button, .stApp li { font-family: 'Barlow', sans-serif; }
.stApp p, .stApp label, .stApp li, .stApp span { color: var(--ink); }
h1, h2, h3 { font-family: 'Oswald', sans-serif !important; font-weight: 600 !important; letter-spacing: .01em; color: var(--ink) !important; }
#MainMenu, footer, [data-testid="stToolbarActions"], [data-testid="stMainMenu"], .stDeployButton { visibility: hidden; }
/* keep the button that reopens a collapsed sidebar visible */
[data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapsedControl"], [data-testid="collapsedControl"] { visibility: visible !important; display: flex !important; }
[data-testid="stExpandSidebarButton"] *, [data-testid="stSidebarCollapsedControl"] *, [data-testid="collapsedControl"] * { color: var(--ink) !important; }
.block-container { max-width: 1120px; padding-top: 1.6rem; }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p { color: var(--muted) !important; }

/* sidebar */
[data-testid="stSidebar"] { background: rgba(24,28,88,.62); backdrop-filter: blur(14px); border-right: 1px solid var(--line); }
[data-testid="stSidebar"] * { color: var(--ink); }

/* top bar + hero */
.topbar { display:flex; align-items:center; justify-content:space-between; margin-bottom: .6rem; }
.brand { display:flex; align-items:center; gap:.6rem; }
.brand span { font-family:'Oswald',sans-serif; font-size:1.35rem; font-weight:600; letter-spacing:.04em; color:#fff; }
.hero { position:relative; display:flex; flex-wrap:wrap; align-items:center; gap:1rem 2rem; padding: 1.4rem 0 2.2rem; }
.hero-text { flex: 1 1 380px; position:relative; z-index:2; }
.hero h1 { font-size: clamp(2.6rem, 6.4vw, 4.6rem); line-height: 1.02; margin: 0 0 1rem; text-transform: uppercase; font-weight: 600; }
.hero .sub { font-size: 1.12rem; font-weight: 500; letter-spacing:.03em; color: var(--muted); max-width: 30rem; margin: 0 0 .5rem; }
.hero .model { font-size: .95rem; color: var(--muted); max-width: 30rem; margin: 0; }
.hero-art { flex: 1 1 340px; max-width: 460px; position:relative; z-index:1; }
.hero-art svg { width:100%; height:auto; display:block; overflow:visible; }
.deco { position:absolute; pointer-events:none; z-index:0; }

/* inputs */
.stTextInput input, .stTextArea textarea { background: rgba(238,242,249,.92); border: 1px solid transparent; border-radius: 14px; color: var(--navy); }
.stTextInput input::placeholder, .stTextArea textarea::placeholder { color: rgba(27,36,112,.5); }
.stTextInput input:focus, .stTextArea textarea:focus { border-color: var(--accent); box-shadow: 0 0 0 3px rgba(143,198,220,.5); }
.stTextInput label p, .stTextArea label p { font-weight: 600; }

/* buttons: translucent pills, white primary pill */
.stButton > button { background: var(--glass-2); color: var(--ink); border-radius: 999px; border: 1px solid var(--line); font-weight: 500; padding: .45rem 1.2rem; transition: background .15s, transform .15s; }
.stButton > button:hover { background: rgba(255,255,255,.20); border-color: var(--ink); color: var(--ink); }
.stButton > button:focus-visible { outline: 3px solid var(--accent); outline-offset: 2px; }
.stButton > button[kind="primary"],
.stButton > button[data-testid="stBaseButton-primary"] { background: var(--btn-bg); border-color: var(--btn-bg); color: var(--btn-text); font-weight: 600; padding: .6rem 2rem; box-shadow: 0 10px 24px rgba(20,24,80,.30); }
.stButton > button[kind="primary"]:hover,
.stButton > button[data-testid="stBaseButton-primary"]:hover { background: var(--btn-bg-hover); border-color: var(--btn-bg-hover); color: var(--btn-text); transform: translateY(-1px); }
.stButton > button[kind="primary"] p, .stButton > button[data-testid="stBaseButton-primary"] p { color: var(--btn-text) !important; }
.stDownloadButton > button { background: var(--btn-bg); color: var(--btn-text); border-radius: 999px; border: 0; font-weight: 600; }

/* tabs, metrics, uploader */
.stTabs [data-baseweb="tab-list"] { gap: 1.8rem; border-bottom: 1px solid var(--line); }
.stTabs [data-baseweb="tab"] p { color: var(--muted); font-weight: 500; font-size: 1.02rem; }
.stTabs [aria-selected="true"] p { color: var(--ink); font-weight: 600; }
.stTabs [data-baseweb="tab-highlight"] { background: var(--ink); height: 3px; }
[data-testid="stMetric"] { background: var(--glass); border: 1px solid var(--line); border-radius: 18px; padding: .9rem 1.1rem; backdrop-filter: blur(8px); }
[data-testid="stFileUploaderDropzone"] { background: var(--glass); border: 1.5px dashed rgba(255,255,255,.55); border-radius: 18px; }

/* verdict card */
.verdict { background: var(--glass); backdrop-filter: blur(10px); border: 1px solid var(--line); border-radius: 22px; padding: 1.3rem 1.5rem; box-shadow: 0 18px 40px rgba(14,18,70,.30); }
.verdict.phish { --c: var(--phish); }
.verdict.safe  { --c: var(--safe); }
.v-title { font-family:'Oswald',sans-serif; font-size: 2.2rem; font-weight: 600; text-transform: uppercase; letter-spacing: .02em; color: var(--c); line-height: 1.1; }
.v-note  { margin: .35rem 0 1.2rem; color: var(--ink); }
.meter   { position: relative; height: 12px; background: var(--track); border-radius: 999px; }
.meter span { display: block; height: 100%; background: var(--c); border-radius: 999px; }
.meter i { position: absolute; top: -5px; width: 3px; height: 22px; background: var(--ink); border-radius: 2px; }
.v-meta  { font-size: .88rem; color: var(--muted); margin-top: .7rem; }

.empty { border: 1.5px dashed rgba(255,255,255,.55); border-radius: 22px; padding: 1.8rem 1.4rem; color: var(--muted); background: rgba(255,255,255,.08); }

.rows .row { padding: .5rem 0; border-bottom: 1px solid var(--line); }
.rows.inline .row { display: flex; justify-content: space-between; gap: 1rem; }
.rows .k { color: var(--muted); font-size: .92rem; }
.rows .v { font-weight: 600; color: var(--ink); }
.rows:not(.inline) .v { display: block; font-weight: 500; word-break: break-word; }

@media (prefers-reduced-motion: reduce) { .stButton > button { transition: none; } }
</style>
""", unsafe_allow_html=True)


def show_verdict(prob, threshold):
    phish = prob >= threshold
    title = "Likely phishing" if phish else "Looks legitimate"
    note = ("Do not click links or reply. Check with the sender through an official channel."
            if phish else
            "No strong phishing signals found. Still be careful with unexpected links.")
    st.markdown(
        f'<div class="verdict {"phish" if phish else "safe"}">'
        f'<div class="v-title">{title}</div><div class="v-note">{note}</div>'
        f'<div class="meter"><span style="width:{prob*100:.0f}%"></span>'
        f'<i style="left:{threshold*100:.0f}%"></i></div>'
        f'<div class="v-meta">Phishing probability {prob:.1%}. The white mark is the flag threshold ({threshold:.2f}).</div>'
        f'</div>', unsafe_allow_html=True)


def rows(items, inline=False):
    """Render (label, value) pairs. Values must already be HTML-safe."""
    body = "".join(f'<div class="row"><span class="k">{k}</span> <span class="v">{v}</span></div>' for k, v in items)
    st.markdown(f'<div class="rows{" inline" if inline else ""}">{body}</div>', unsafe_allow_html=True)


URL_RE = re.compile(r"https?://[^\s<>\"']+", re.I)
PRESSURE_WORDS = ["urgent", "immediately", "within 24 hours", "suspended", "locked", "expires",
                  "act now", "verify", "confirm your", "password", "card details"]


def quick_checks(text):
    """Simple pattern checks shown next to the verdict. They are not part of the model."""
    domains = sorted({re.sub(r"^https?://", "", u).split("/")[0].lower() for u in URL_RE.findall(text)})
    low = text.lower()
    return domains, [w for w in PRESSURE_WORDS if w in low]


# ---------------------------------------------------------------- model
@st.cache_resource(show_spinner="Loading the SnareScan model…")
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    try:
        info_path = hf_hub_download(MODEL_ID, "model_info.json")
        info = json.loads(Path(info_path).read_text(encoding="utf-8"))
    except Exception:
        info = {}
    return tokenizer, model, device, info


def phishing_probability(texts, tokenizer, model, device, batch_size=32):
    probs = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        enc = tokenizer(batch, truncation=True, max_length=MAX_LENGTH, padding=True, return_tensors="pt").to(device)
        with torch.no_grad():
            logits = model(**enc).logits
        probs.extend(torch.softmax(logits, dim=-1)[:, 1].tolist())
    return probs


tokenizer, model, device, info = load_model()

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.subheader("Sensitivity")
    options = {"Default (0.50)": 0.5}
    if "dev_threshold" in info:
        options[f"Validation-tuned ({info['dev_threshold']:.2f})"] = float(info["dev_threshold"])
    choice = st.radio("Flag as phishing when the probability is at least", list(options), index=0)
    threshold = options[choice]
    st.caption("A lower threshold flags more emails as phishing.")

    st.subheader("About the model")
    about = [("Base model", html.escape(str(info.get("base_model", "distilbert-base-uncased")))),
             ("Training data", html.escape(str(info.get("training_data", "Enron-v2 + E-PhishLLM")))),
             ("Running on", device.upper())]
    if "seed" in info:
        about.append(("Seed", html.escape(str(info["seed"]))))
    rows(about)

    test = info.get("test_at_0.5")
    if test:
        st.subheader("Held-out test results")
        st.caption(f"{info.get('test_n', 3451):,} unseen E-PhishLLM emails, threshold 0.50")
        scores = [("Phishing F1", f"{test['f1_binary_phishing']:.4f}"),
                  ("Macro-F1", f"{test['f1_macro']:.4f}"),
                  ("Precision", f"{test['precision_phishing']:.4f}"),
                  ("Recall", f"{test['recall_phishing']:.4f}")]
        if "auroc" in test:
            scores.append(("AUROC", f"{test['auroc']:.4f}"))
        rows(scores, inline=True)

# ---------------------------------------------------------------- samples
EXAMPLES = {
    "Phishing sample": [
        ("Urgent: Your account access will be suspended",
         "Dear Customer,\n\nWe detected unusual sign-in activity on your Northbridge Bank account. "
         "To avoid permanent suspension, please verify your identity within 24 hours by confirming "
         "your username, password and card details at the secure link below:\n\n"
         "http://northbridge-secure-verify.com/login\n\nFailure to respond will result in your account "
         "being locked.\n\nNorthbridge Bank Security Team"),
        ("Your package could not be delivered",
         "Hello,\n\nWe tried to deliver your parcel but the address was incomplete. Pay a small "
         "redelivery fee of $1.99 within 12 hours or the package will be returned to the sender:\n\n"
         "http://parcel-redelivery-fee.net/pay\n\nThank you,\nDelivery Support"),
        ("Action required: Password expires today",
         "Dear user,\n\nYour email password expires today. Click the link below to keep the same "
         "password and avoid losing access to your mailbox:\n\n"
         "http://mail-password-update.info/keep\n\nIT Helpdesk"),
        ("Congratulations! You have won a $500 gift card",
         "You have been selected as our lucky winner. To claim your $500 gift card, enter your "
         "full name, phone number and credit card details to cover shipping:\n\n"
         "http://claim-your-reward-now.com\n\nOffer expires in 2 hours!"),
    ],
    "Legitimate sample": [
        ("Notes from Thursday's project meeting",
         "Hi team,\n\nThanks for joining the meeting yesterday. As agreed, Ana will finish the data "
         "cleaning by Monday, and I will draft the methodology section. Our next check-in is on "
         "Thursday at 3 PM in Room 204.\n\nLet me know if I missed anything.\n\nBest,\nMarco"),
        ("Lunch tomorrow?",
         "Hey Sam,\n\nAre you free for lunch tomorrow around noon? There's a new place near the "
         "office I'd like to try. Let me know and I'll book a table.\n\nCheers,\nLee"),
        ("Updated schedule for next week's workshop",
         "Hello everyone,\n\nPlease find the updated schedule for next week's workshop. Sessions now "
         "start at 9:30 AM instead of 9:00. Slides will be shared after each session.\n\n"
         "Regards,\nProf. Reyes"),
        ("Draft report attached for your review",
         "Hi Priya,\n\nI've finished the first draft of the quarterly report. Could you review the "
         "summary section and send me your comments by Friday? No rush on the appendix.\n\nThanks,\nDaniel"),
    ],
}

# ---------------------------------------------------------------- hero
# Iceberg: the tip is what an email shows you, the mass below the waterline is what it hides.
# A fishing line and hook nod to the "phishing" pun.
HERO = """
<div class="topbar">
  <div class="brand">
    <svg width="34" height="34" viewBox="0 0 34 34" fill="none" aria-hidden="true">
      <circle cx="17" cy="17" r="12" stroke="#fff" stroke-width="3" stroke-dasharray="58 18" stroke-linecap="round" transform="rotate(-40 17 17)"/>
      <circle cx="17" cy="17" r="3" fill="#fff"/>
    </svg>
    <span>SnareScan</span>
  </div>
</div>

<div class="hero">
  <svg class="deco" style="left:44%;top:6%" width="26" height="26" viewBox="0 0 26 26" aria-hidden="true"><path d="M13 3 L24 22 H2 Z" fill="none" stroke="#DDC57A" stroke-width="3" stroke-linejoin="round"/></svg>
  <svg class="deco" style="left:2%;top:62%" width="22" height="22" viewBox="0 0 22 22" aria-hidden="true"><circle cx="11" cy="11" r="8" fill="none" stroke="#D99AB8" stroke-width="3"/></svg>
  <svg class="deco" style="right:4%;top:2%" width="22" height="22" viewBox="0 0 22 22" aria-hidden="true"><path d="M11 3 L20 18 H2 Z" fill="none" stroke="#fff" stroke-opacity=".6" stroke-width="2" stroke-linejoin="round"/></svg>
  <svg class="deco" style="left:36%;bottom:6%" width="28" height="28" viewBox="0 0 28 28" aria-hidden="true"><circle cx="14" cy="14" r="10" fill="none" stroke="#D99AB8" stroke-width="4"/></svg>

  <div class="hero-text">
    <h1>Phishing hides below the surface</h1>
    <p class="sub">Paste an email and see what is underneath.</p>
    <p class="model">The model is DistilBERT, fine-tuned on Enron-v2 and E-PhishLLM.</p>
  </div>

  <div class="hero-art">
    <svg viewBox="0 0 420 380" role="img" aria-label="An iceberg with a fishing hook hanging beside it">
      <defs>
        <linearGradient id="tip" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#EEF2F9"/><stop offset="1" stop-color="#A9C4DE"/></linearGradient>
        <linearGradient id="deep" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#7DAEDB" stop-opacity=".9"/><stop offset="1" stop-color="#26397F" stop-opacity=".9"/></linearGradient>
        <linearGradient id="sea" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#FFFFFF" stop-opacity=".10"/><stop offset="1" stop-color="#1B2470" stop-opacity=".30"/></linearGradient>
      </defs>
      <rect x="0" y="125" width="420" height="255" rx="24" fill="url(#sea)"/>
      <!-- submerged mass -->
      <path d="M118 126 H300 L262 236 L214 352 L168 236 Z" fill="url(#deep)"/>
      <path d="M118 126 L168 236 M168 236 L214 352 M214 352 L262 236 M262 236 L300 126 M168 236 H262 M214 126 L214 352" stroke="#fff" stroke-opacity=".18" stroke-width="1.5" fill="none"/>
      <!-- tip -->
      <path d="M150 126 L172 76 L192 88 L216 40 L242 82 L264 68 L286 126 Z" fill="url(#tip)"/>
      <path d="M216 40 L192 88 L206 126 M216 40 L242 82 L228 126 M172 76 L192 88" stroke="#8FB0CE" stroke-opacity=".7" stroke-width="1.5" fill="none"/>
      <!-- waterline -->
      <path d="M24 126 H396" stroke="#fff" stroke-opacity=".75" stroke-width="2" stroke-linecap="round"/>
      <!-- fish -->
      <g fill="#141C5C" opacity=".8">
        <path d="M70 190 q18 -12 34 0 q-16 12 -34 0 Z M104 190 l10 -8 v16 Z"/>
        <path d="M52 238 q13 -9 25 0 q-12 9 -25 0 Z M77 238 l8 -6 v12 Z"/>
        <path d="M330 232 q16 -11 30 0 q-14 11 -30 0 Z M360 232 l9 -7 v14 Z"/>
      </g>
      <!-- fishing line and hook -->
      <path d="M338 0 V176 q0 24 -18 24 q-15 0 -15 -15" stroke="#EEF2F9" stroke-width="2.5" fill="none" stroke-linecap="round"/>
      <circle cx="338" cy="6" r="3.5" fill="#EEF2F9"/>
    </svg>
  </div>
</div>
"""
st.markdown(HERO, unsafe_allow_html=True)

tab_single, tab_batch = st.tabs(["Single email", "Batch (CSV)"])

with tab_single:
    left, right = st.columns([3, 2], gap="large")

    with left:
        st.caption("Load a sample email")
        sample_cols = st.columns(3)
        for col, (name, pool) in zip(sample_cols, EXAMPLES.items()):
            if col.button(name, key=f"sample_{name}"):
                last = st.session_state.get(f"last_{name}")
                choices = [e for e in pool if e[0] != last] or pool
                sample_subject, sample_body = random.choice(choices)
                st.session_state[f"last_{name}"] = sample_subject
                st.session_state["subject"] = sample_subject
                st.session_state["body"] = sample_body
                st.session_state.pop("result", None)

        subject = st.text_input("Subject", key="subject")
        body = st.text_area("Body", key="body", height=260)

        if st.button("Check email", type="primary"):
            text = f"{subject.strip()} {body.strip()}".strip()   # same subject + body format used in training
            if not text:
                st.session_state.pop("result", None)
                st.warning("Enter a subject or body first.")
            else:
                prob = phishing_probability([text], tokenizer, model, device)[0]
                n_tokens = len(tokenizer(text, truncation=False)["input_ids"])
                st.session_state["result"] = {"prob": prob, "text": text, "n_tokens": n_tokens}

    with right:
        result = st.session_state.get("result")
        if result is None:
            st.markdown('<div class="empty">The result appears here after you check an email.</div>',
                        unsafe_allow_html=True)
        else:
            show_verdict(result["prob"], threshold)
            if result["n_tokens"] > MAX_LENGTH:
                st.caption(f"This email has {result['n_tokens']} tokens. Only the first {MAX_LENGTH} were read.")
            domains, words = quick_checks(result["text"])
            st.markdown("**Quick checks**")
            st.caption("Simple pattern checks, separate from the model's prediction.")
            rows([("Links in the email", ", ".join(html.escape(d) for d in domains) or "None found"),
                  ("Pressure or credential wording", ", ".join(words) or "None found")])

with tab_batch:
    st.write("Upload a CSV with a **text** column, or **subject** and **body** columns. "
             "If it also has a **label** column (0 = legitimate, 1 = phishing), accuracy is shown.")
    upload = st.file_uploader("CSV file", type=["csv"])
    if upload is not None:
        df = pd.read_csv(upload)
        if "text" in df.columns:
            texts = df["text"].fillna("").astype(str).tolist()
        elif {"subject", "body"}.issubset(df.columns):
            texts = (df["subject"].fillna("").astype(str).str.strip() + " " +
                     df["body"].fillna("").astype(str).str.strip()).str.strip().tolist()
        else:
            st.error("The CSV needs a 'text' column, or both 'subject' and 'body' columns.")
            st.stop()
        with st.spinner(f"Classifying {len(texts):,} emails…"):
            probs = phishing_probability(texts, tokenizer, model, device)
        df["phishing_probability"] = probs
        df["prediction"] = ["phishing" if p >= threshold else "legitimate" for p in probs]

        flagged = int((df["prediction"] == "phishing").sum())
        m1, m2, m3 = st.columns(3)
        m1.metric("Emails checked", f"{len(df):,}")
        m2.metric("Flagged as phishing", f"{flagged:,}")
        if "label" in df.columns:
            correct = (df["label"].astype(int) == (df["prediction"] == "phishing").astype(int)).mean()
            m3.metric("Accuracy vs label column", f"{correct:.2%}")

        st.dataframe(
            df,
            column_config={"phishing_probability": st.column_config.ProgressColumn(
                "Phishing probability", min_value=0.0, max_value=1.0, format="%.2f")},
        )
        buf = io.StringIO()
        df.to_csv(buf, index=False)
        st.download_button("Download results CSV", buf.getvalue(), "snarescan_predictions.csv", "text/csv")

st.caption("Results come from in-domain testing on held-out E-PhishLLM emails and may not reflect real-world accuracy. "
           "Always verify suspicious emails through official channels.")