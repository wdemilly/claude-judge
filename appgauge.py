# app.py — Claude-as-Judge Calibration
# One-off diagnostic. Upload labeled_corpus.json, send each doc to Claude
# for a 0-100 human-likelihood score, compare to Originality labels.
# Pass criterion: Pearson >= 0.65.

import streamlit as st
import anthropic
import json
import re
import io
import csv
import numpy as np
import matplotlib.pyplot as plt

st.set_page_config(page_title="Claude Judge Calibration", layout="wide")
st.title("Claude-as-Judge Calibration")
st.caption("Pass criterion: Pearson >= 0.65 against Originality labels.")

# ---- API key from Streamlit secrets ----
api_key = st.secrets.get("ANTHROPIC_API_KEY", "")
if not api_key:
    st.error("ANTHROPIC_API_KEY is not set. Add it under Streamlit Cloud > App settings > Secrets.")
    st.stop()

# ---- Upload ----
uploaded = st.file_uploader("Upload labeled_corpus.json", type=["json"])
if uploaded is None:
    st.info("Waiting for labeled_corpus.json.")
    st.stop()

try:
    corpus = json.load(uploaded)
except Exception as e:
    st.error(f"Could not parse JSON: {e}")
    st.stop()

# Accept list or dict-of-lists layouts
if isinstance(corpus, dict):
    for key in ("docs", "documents", "items", "data"):
        if key in corpus and isinstance(corpus[key], list):
            corpus = corpus[key]
            break

if not isinstance(corpus, list) or len(corpus) == 0:
    st.error("Expected a list of documents in labeled_corpus.json.")
    st.stop()

# Find the text and label fields
def pick_field(d, candidates):
    for k in candidates:
        if k in d and d[k] is not None:
            return k
    return None

sample = corpus[0]
text_field = pick_field(sample, ["text", "content", "body", "passage", "draft"])
label_field = pick_field(sample, ["score", "label", "originality_score", "human_score",
                                  "originality", "ai_score"])

if text_field is None or label_field is None:
    st.error(f"Could not auto-detect fields. Keys found: {list(sample.keys())}")
    st.stop()

st.success(f"Loaded {len(corpus)} documents. Text field: '{text_field}'. Label field: '{label_field}'.")

# ---- Scoring prompt ----
SCORING_PROMPT = """You are estimating whether a short passage of historical-romance prose
was written by a human or produced by an AI language model. The target detector
you are calibrating against reads the following signals as AI-authored:

- rhythmic uniformity across consecutive sentences
- "not X but Y" oppositional constructions
- "the way [pronoun] [verb]" framings
- high em-dash density
- reflexive or named emotion rather than rendered / embodied emotion
- a particular register of literary polish (balanced clauses, generic metaphor)

Respond on exactly two lines, nothing else:
SCORE: <integer 0-100, where 100 = confidently human, 0 = confidently AI>
REASON: <one sentence>

Passage:
---
{text}
---"""

def parse_reply(text):
    score, reason = None, ""
    m = re.search(r"SCORE:\s*(\d+)", text)
    if m:
        try:
            score = int(m.group(1))
            score = max(0, min(100, score))
        except ValueError:
            pass
    m = re.search(r"REASON:\s*(.+)", text)
    if m:
        reason = m.group(1).strip().splitlines()[0]
    return score, reason

# ---- Run ----
model_choice = st.selectbox("Model", ["claude-sonnet-4-6", "claude-opus-4-6", "claude-opus-4-7"], index=0)

if st.button("Run Calibration", type="primary"):
    client = anthropic.Anthropic(api_key=api_key)
    results = []
    prog = st.progress(0.0)
    status = st.empty()

    for i, doc in enumerate(corpus):
        text = str(doc.get(text_field, "")).strip()
        label = doc.get(label_field)
        doc_id = doc.get("id", doc.get("doc_id", i))

        if not text or label is None:
            results.append({"doc_id": doc_id, "label": label, "pred": None, "reason": "skipped: missing text or label"})
        else:
            try:
                resp = client.messages.create(
                    model=model_choice,
                    max_tokens=200,
                    messages=[{"role": "user", "content": SCORING_PROMPT.format(text=text)}],
                )
                reply = "".join(b.text for b in resp.content if hasattr(b, "text"))
                pred, reason = parse_reply(reply)
                results.append({"doc_id": doc_id, "label": label, "pred": pred, "reason": reason or reply[:120]})
            except Exception as e:
                results.append({"doc_id": doc_id, "label": label, "pred": None, "reason": f"ERROR: {e}"})

        prog.progress((i + 1) / len(corpus))
        status.text(f"Scored {i + 1}/{len(corpus)}")

    # ---- Metrics ----
    valid = [r for r in results if r["pred"] is not None and r["label"] is not None]
    if len(valid) < 2:
        st.error("Not enough valid predictions to compute metrics.")
        st.stop()

    y_true = np.array([float(r["label"]) for r in valid])
    y_pred = np.array([float(r["pred"]) for r in valid])

    pearson = float(np.corrcoef(y_true, y_pred)[0, 1])
    mae_all = float(np.mean(np.abs(y_true - y_pred)))

    band_80_95 = (y_true >= 80) & (y_true < 95)
    mae_80_95 = float(np.mean(np.abs(y_true[band_80_95] - y_pred[band_80_95]))) if band_80_95.any() else None
    band_95 = y_true >= 95
    mae_95 = float(np.mean(np.abs(y_true[band_95] - y_pred[band_95]))) if band_95.any() else None

    pred_ship = y_pred >= 95
    actual_ship = y_true >= 95
    tp = int(((pred_ship) & (actual_ship)).sum())
    fp = int(((pred_ship) & (~actual_ship)).sum())
    fn = int(((~pred_ship) & (actual_ship)).sum())
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    st.subheader("Results")
    c1, c2, c3 = st.columns(3)
    c1.metric("Pearson", f"{pearson:.3f}")
    c2.metric("MAE overall", f"{mae_all:.2f}")
    c3.metric("n valid", f"{len(valid)}/{len(corpus)}")

    c4, c5 = st.columns(2)
    c4.metric("MAE 80-95", f"{mae_80_95:.2f}" if mae_80_95 is not None else "n/a")
    c5.metric("MAE 95+", f"{mae_95:.2f}" if mae_95 is not None else "n/a")

    c6, c7 = st.columns(2)
    c6.metric("95-gate precision", f"{precision:.2f}")
    c7.metric("95-gate recall", f"{recall:.2f}")

    # ---- Verdict ----
    if pearson >= 0.65:
        st.success(f"Pearson {pearson:.3f} >= 0.65. Claude-as-judge is viable as Stage F.")
    else:
        st.warning(f"Pearson {pearson:.3f} < 0.65. Method does not clear the gate.")

    # ---- Scatter ----
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(y_true, y_pred, alpha=0.6, s=30)
    ax.plot([0, 100], [0, 100], "k--", alpha=0.3)
    ax.set_xlabel("Originality label (human %)")
    ax.set_ylabel("Claude prediction (human %)")
    ax.set_title(f"Claude judge vs Originality (Pearson = {pearson:.3f}, n={len(valid)})")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.2)
    st.pyplot(fig)

    png_buf = io.BytesIO()
    fig.savefig(png_buf, format="png", dpi=120, bbox_inches="tight")
    png_buf.seek(0)
    st.download_button("Download scatter (PNG)", png_buf, "claude_judge_scatter.png", "image/png")

    # ---- CSV download ----
    csv_buf = io.StringIO()
    writer = csv.DictWriter(csv_buf, fieldnames=["doc_id", "label", "pred", "reason"])
    writer.writeheader()
    for r in results:
        writer.writerow(r)
    st.download_button("Download results (CSV)", csv_buf.getvalue(),
                       "claude_judge_results.csv", "text/csv")

    # ---- Report (txt) ----
    report = io.StringIO()
    report.write("CLAUDE-AS-JUDGE CALIBRATION REPORT\n")
    report.write("=" * 50 + "\n\n")
    report.write(f"Model:            {model_choice}\n")
    report.write(f"Docs evaluated:   {len(corpus)}\n")
    report.write(f"Valid predictions:{len(valid)}\n\n")
    report.write(f"Pearson:          {pearson:.3f}\n")
    report.write(f"MAE overall:      {mae_all:.2f}\n")
    report.write(f"MAE 80-95 band:   {mae_80_95:.2f}\n" if mae_80_95 is not None else "MAE 80-95 band:   n/a\n")
    report.write(f"MAE 95+ band:     {mae_95:.2f}\n" if mae_95 is not None else "MAE 95+ band:     n/a\n")
    report.write(f"95-gate precision:{precision:.2f}\n")
    report.write(f"95-gate recall:   {recall:.2f}\n\n")
    report.write(f"Verdict: {'PASS' if pearson >= 0.65 else 'FAIL'} (threshold 0.65)\n")
    st.download_button("Download report (TXT)", report.getvalue(),
                       "claude_judge_report.txt", "text/plain")
