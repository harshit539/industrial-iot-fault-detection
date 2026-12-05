import math
import re
import joblib
import numpy as np
import pandas as pd
import altair as alt
import streamlit as st

st.set_page_config(page_title="Sensor Fault Detection Under Noise", page_icon="⚙️", layout="wide")

# dark mode: follows the Streamlit theme by default, can be switched from the sidebar
try:
    _sys_dark = st.context.theme.type == "dark"
except Exception:
    _sys_dark = False
st.session_state.setdefault("dark", _sys_dark)
dark = st.sidebar.toggle("Dark mode", key="dark")

if dark:
    INK, MUTED, LINE = "#E6EDF3", "#9AA9B8", "#2E3D4D"
    OK, WARN, BAD = "#2FC4B0", "#F0B429", "#FF7A59"
    PAPER, CARD, SIDE, GRID = "#0E1621", "#172231", "#121C28", "#2A3846"
else:
    INK, MUTED, LINE = "#12263F", "#5B6B7F", "#D3DBE3"
    OK, WARN, BAD = "#0E8F7E", "#E0A100", "#E4572E"
    PAPER, CARD, SIDE, GRID = "#EDF1F4", "#FFFFFF", "#E1E8EE", "#DDE4EB"
MAJORITY_ACC = 0.966  # test-set accuracy of "always normal" (96.6% of AI4I machines are normal)
PALETTE = ["#2F6DB5", "#7A8FA6", "#C98A2B", "#8A6FB0", "#4E9F6F", "#B85C6B", "#5FA3B8", "#9A9A55"]

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@600;700&family=IBM+Plex+Sans:wght@400;500;600&display=swap');
:root{--ink:__INK__;--muted:__MUTED__;--line:__LINE__;--paper:__PAPER__;--ok:__OK__;--warn:__WARN__;--bad:__BAD__;--card:__CARD__;--side:__SIDE__;}
html,body,.stApp,[data-testid="stAppViewContainer"]{background:var(--paper)!important;color:var(--ink);
  font-family:'IBM Plex Sans',system-ui,sans-serif;}
[data-testid="stHeader"]{background:transparent;}
#MainMenu,footer{visibility:hidden;}
.block-container{max-width:1180px;padding-top:2.4rem;padding-bottom:3rem;}
[data-testid="stSidebar"]{background:var(--side);border-right:1px solid var(--line);}
[data-testid="stWidgetLabel"] p{font-weight:500;color:var(--ink);}
.stButton>button{border-radius:4px;border:1px solid var(--line);background:var(--card);color:var(--ink);font-weight:500;}
.stButton>button:hover{border-color:var(--ink);color:var(--ink);}
button[data-baseweb="tab"] p{font-weight:500;font-size:1rem;}
.hero-title{font-family:'Barlow Condensed',sans-serif;font-weight:700;font-size:3.3rem;line-height:1;
  letter-spacing:-.01em;color:var(--ink);margin:0;}
.hero-sub{max-width:64ch;color:var(--muted);font-size:1.02rem;line-height:1.55;margin:.8rem 0 0 0;}
.hero-rule{border:0;border-top:1px solid var(--line);margin:1.5rem 0 1.2rem 0;}
.sec{font-family:'Barlow Condensed',sans-serif;font-size:1.75rem;font-weight:600;margin:1.6rem 0 .1rem 0;color:var(--ink);}
.sec-note{color:var(--muted);font-size:.92rem;margin:0 0 .9rem 0;}
.verdict{background:var(--card);border:1px solid var(--line);border-top:5px solid var(--c);border-radius:6px;padding:1.1rem 1.4rem .6rem 1.4rem;}
.v-head{font-family:'Barlow Condensed',sans-serif;font-size:2.6rem;font-weight:700;line-height:1.05;color:var(--c);}
.v-sub{color:var(--muted);font-size:.92rem;margin-top:.25rem;}
.v-meta{display:flex;gap:1.6rem;border-top:1px solid var(--line);margin-top:.4rem;padding:.7rem 0 .5rem 0;font-size:.88rem;color:var(--muted);}
.v-meta b{display:block;color:var(--ink);font-size:1.02rem;font-weight:600;}
.zline{font-size:.8rem;color:var(--muted);margin:-.55rem 0 .7rem 0;font-variant-numeric:tabular-nums;}
.zline b{color:var(--c);font-weight:600;}
.votes{display:flex;gap:4px;margin:.2rem 0 .5rem 0;}
.votes i{flex:1;height:10px;border-radius:2px;background:var(--c);}
.tiles{display:grid;grid-template-columns:repeat(auto-fill,minmax(185px,1fr));gap:10px;}
.tile{background:var(--card);border:1px solid var(--line);border-left:4px solid var(--c);border-radius:4px;padding:.55rem .8rem;}
.tile.sel{outline:2px solid var(--ink);outline-offset:1px;}
.t-name{font-weight:600;font-size:.9rem;}
.t-res{font-size:.84rem;color:var(--muted);font-variant-numeric:tabular-nums;}
.foot{color:var(--muted);font-size:.82rem;margin-top:2.5rem;}
</style>
"""

DARK_EXTRA = """
<style>
:root{color-scheme:dark;}
[data-testid="stMarkdownContainer"] p:not([class]),[data-testid="stMarkdownContainer"] li,
[data-testid="stSidebar"] h1,[data-testid="stSidebar"] h2,[data-testid="stSidebar"] h3,
[data-testid="stWidgetLabel"] p,[data-testid="stWidgetLabel"] label,
[data-testid="stRadio"] *,[data-testid="stCheckbox"] *,[data-testid="stToggle"] *,
button[data-baseweb="tab"] p,[data-testid="stSliderThumbValue"],
.stButton button p,[data-testid="stDownloadButton"] button p{color:var(--ink)!important;}
[data-testid="stCaptionContainer"],[data-testid="stCaptionContainer"] *,
[data-testid="stTickBarMin"],[data-testid="stTickBarMax"]{color:var(--muted)!important;}
[data-baseweb="select"]>div,[data-baseweb="input"],[data-baseweb="base-input"],
[data-baseweb="input"] input,[data-testid="stNumberInput"] button,
[data-testid="stDownloadButton"] button{background:var(--card)!important;color:var(--ink)!important;border-color:var(--line)!important;}
[data-baseweb="select"] *{color:var(--ink)!important;}
[data-baseweb="popover"] ul,[data-baseweb="menu"],[data-baseweb="popover"] li{background:var(--card)!important;color:var(--ink)!important;}
[data-testid="stToolbar"] button,[data-testid="stToolbar"] span{color:var(--ink)!important;}
[data-testid="stDataFrame"]{filter:invert(.92) hue-rotate(180deg);}
</style>
"""
for _k, _v in {"INK": INK, "MUTED": MUTED, "LINE": LINE, "PAPER": PAPER, "OK": OK,
               "WARN": WARN, "BAD": BAD, "CARD": CARD, "SIDE": SIDE}.items():
    CSS = CSS.replace(f"__{_k}__", _v)
st.markdown(CSS + (DARK_EXTRA if dark else ""), unsafe_allow_html=True)


def H(s):
    st.markdown(re.sub(r"\n\s*", "", s.strip()), unsafe_allow_html=True)


def stretch(fn, *a, **k):
    try:
        return fn(*a, width="stretch", **k)
    except TypeError:
        return fn(*a, use_container_width=True, **k)


@st.cache_resource
def load_bundle(path="fault_detection_bundle.joblib"):
    return joblib.load(path)


try:
    bundle = load_bundle()
except FileNotFoundError:
    st.error("`fault_detection_bundle.joblib` nahi mila. Pehle notebook ka Cell 4 run karke bundle save karo.")
    st.stop()

scaler, models = bundle["scaler"], bundle["models"]
feature_cols, feature_stats, results_df = bundle["feature_cols"], bundle["feature_stats"], bundle["results_df"]
noise_levels = sorted(models.keys())

# ---------------- header ----------------
H("""<p class="hero-title">Sensor fault detection under noise</p>
<p class="hero-sub">Binary fault classification (normal 0, faulty 1) on the AI4I 2020 predictive-maintenance data.
Set the sensor readings, add Gaussian noise, and see whether the classifiers still agree.</p>
<hr class="hero-rule">""")

# ---------------- sidebar ----------------
st.sidebar.markdown("### Model settings")
sigma = st.sidebar.select_slider("Gaussian noise level (σ)", options=noise_levels, value=noise_levels[0],
                                 help="Noise level the model was trained and tested with. 0.0 means clean data.")
model_names = list(models[sigma].keys())
selected = st.sidebar.selectbox("Classification model", model_names,
                                index=model_names.index("Random Forest") if "Random Forest" in model_names else 0)
live_noise = st.sidebar.checkbox("Add live noise to the current reading", value=sigma > 0.0,
                                 help="Adds N(0, σ²) to the standardised sensor values before predicting.")
seed = st.sidebar.number_input("Noise seed", 0, 9999, 42, 1)

# ---------------- sensor panel + verdict ----------------
# Machine states built from the failure rules documented for AI4I 2020.
# Order: air temp [K], process temp [K], speed [rpm], torque [Nm], tool wear [min]
PRESETS = {
    "nominal": [300.0, 310.0, 1539, 40.0, 108],
    "worn": [300.0, 310.0, 1500, 40.0, 240],
    "overstrain": [300.0, 310.0, 1400, 68.0, 215],
    "heat": [303.0, 310.5, 1300, 40.0, 100],
    "power": [300.0, 310.0, 1300, 70.0, 100],
}


def preset(kind):
    rng = np.random.default_rng()
    for i, c in enumerate(feature_cols):
        s = feature_stats[c]
        lo, hi = float(s["min"]), float(s["max"])
        if kind == "random" or kind not in PRESETS or len(PRESETS[kind]) != len(feature_cols):
            v = float(rng.uniform(lo, hi))
        else:
            v = float(PRESETS[kind][i])
        st.session_state[f"s{i}"] = min(max(v, lo), hi)


for i, c in enumerate(feature_cols):
    st.session_state.setdefault(f"s{i}", float(feature_stats[c]["mean"]))

left, right = st.columns([1.2, 1], gap="large")

with left:
    H('<p class="sec" style="margin-top:0">Sensor readings</p>'
      '<p class="sec-note">Drag the sliders, or load a machine state based on the failure modes documented for this dataset.</p>')
    labels = [("Nominal", "nominal"), ("Worn tool", "worn"), ("Overstrain", "overstrain"),
              ("Heat dissipation", "heat"), ("Power surge", "power"), ("Random", "random")]
    for row in (labels[:3], labels[3:]):
        for col, (lbl, k) in zip(st.columns(3), row):
            col.button(lbl, key=f"p_{k}", on_click=preset, args=(k,))
    raw, zs = {}, []
    grid = st.columns(2)
    for i, c in enumerate(feature_cols):
        s = feature_stats[c]
        lo, hi = float(s["min"]), float(s["max"])
        if hi <= lo:
            hi = lo + 1.0
        step = round((hi - lo) / 200.0, 4) or 0.01
        with grid[i % 2]:
            raw[c] = st.slider(c, lo, hi, step=step, key=f"s{i}")
            try:
                z = (raw[c] - scaler.mean_[i]) / scaler.scale_[i]
            except Exception:
                z = (raw[c] - float(s["mean"])) / ((hi - lo) / 4)
            zs.append(z)
            tag, colr = (("near typical", OK) if abs(z) < 1 else ("unusual", WARN) if abs(z) < 2 else ("extreme", BAD))
            H(f'<div class="zline" style="--c:{colr}">z = <b>{z:+.2f}</b> ({tag})</div>')

input_df = pd.DataFrame([raw], columns=feature_cols)
scaled = scaler.transform(input_df)
noise = np.random.default_rng(int(seed)).normal(0.0, sigma, scaled.shape) if (live_noise and sigma > 0) else np.zeros_like(scaled)
final = scaled + noise


def score_of(m):
    if hasattr(m, "predict_proba"):
        return float(m.predict_proba(final)[0][1])
    return float(1 / (1 + np.exp(-m.decision_function(final)[0])))


model = models[sigma][selected]
pred = int(model.predict(final)[0])
p = score_of(model)
has_proba = hasattr(model, "predict_proba")


def arc(a, b_, r=92, cx=120, cy=112):
    def pt(q):
        t = math.pi * (1 - q)
        return cx + r * math.cos(t), cy - r * math.sin(t)
    (x0, y0), (x1, y1) = pt(a), pt(b_)
    return f"M{x0:.2f} {y0:.2f}A{r} {r} 0 0 1 {x1:.2f} {y1:.2f}"


def gauge(p):
    t = math.pi * (1 - p)
    nx, ny = 120 + 64 * math.cos(t), 112 - 64 * math.sin(t)
    zc = OK if p < .4 else WARN if p < .7 else BAD
    tx0, ty0 = 120 + 82 * math.cos(math.pi / 2), 112 - 82 * math.sin(math.pi / 2)
    tx1, ty1 = 120 + 102 * math.cos(math.pi / 2), 112 - 102 * math.sin(math.pi / 2)
    return f"""<svg viewBox="0 0 240 160" width="100%" style="max-width:340px;display:block;margin:0 auto">
<path d="{arc(0, .4)}" stroke="{OK}" stroke-opacity=".22" stroke-width="16" fill="none"/>
<path d="{arc(.4, .7)}" stroke="{WARN}" stroke-opacity=".28" stroke-width="16" fill="none"/>
<path d="{arc(.7, 1)}" stroke="{BAD}" stroke-opacity=".25" stroke-width="16" fill="none"/>
<path d="{arc(0, max(p, .004))}" stroke="{zc}" stroke-width="16" fill="none"/>
<line x1="{tx0:.1f}" y1="{ty0:.1f}" x2="{tx1:.1f}" y2="{ty1:.1f}" stroke="{INK}" stroke-width="2"/>
<line x1="120" y1="112" x2="{nx:.1f}" y2="{ny:.1f}" stroke="{INK}" stroke-width="3" stroke-linecap="round"/>
<circle cx="120" cy="112" r="7" fill="{INK}"/>
<text x="26" y="132" font-size="11" fill="{MUTED}" text-anchor="middle">0</text>
<text x="214" y="132" font-size="11" fill="{MUTED}" text-anchor="middle">100</text>
<text x="120" y="152" font-size="34" font-weight="700" fill="{INK}" text-anchor="middle"
 style="font-family:'Barlow Condensed',sans-serif">{p * 100:.0f}%</text></svg>"""


with right:
    c = BAD if pred else OK
    head = "Fault likely" if pred else "Operating normally"
    band = "Low" if p < .4 else "Medium" if p < .7 else "High"
    H(f"""<div class="verdict" style="--c:{c}">
<div class="v-head">{head}</div>
<div class="v-sub">{selected} at noise σ = {sigma}</div>
{gauge(p)}
<div class="v-meta"><div>{'Fault probability' if has_proba else 'Fault score (sigmoid)'}<b>{p * 100:.1f}%</b></div>
<div>Risk band<b>{band}</b></div><div>Class<b>{pred}</b></div></div></div>""")
    if not has_proba:
        st.caption("This model has no predict_proba, so the score is a sigmoid of its decision function, not a calibrated probability.")

# ---------------- consensus ----------------
tiles, votes = [], []
for n, m in models[sigma].items():
    pr, sc = int(m.predict(final)[0]), score_of(m)
    votes.append(pr)
    col_ = BAD if pr else OK
    tiles.append(f'<div class="tile{" sel" if n == selected else ""}" style="--c:{col_}">'
                 f'<div class="t-name">{n}</div><div class="t-res">{"Faulty" if pr else "Normal"} at {sc * 100:.0f}%</div></div>')
nf = sum(votes)
verdict = "Faulty" if nf > len(votes) / 2 else "Normal"
H('<p class="sec">Model consensus</p>')
H(f'<p class="sec-note">{nf} of {len(votes)} models vote faulty on this reading. Majority verdict: <b>{verdict}</b>.</p>')
H('<div class="votes">' + "".join(f'<i style="--c:{BAD if v else OK}"></i>' for v in votes) + "</div>")
H('<div class="tiles">' + "".join(tiles) + "</div>")

# ---------------- tabs ----------------
H('<p class="sec">Benchmarks</p>')
t1, t2, t3 = st.tabs(["Noise robustness", "Benchmark table", "Under the hood"])
metric_cols = [c for c in results_df.columns if c not in ("Model", "Noise (sigma)")
               and pd.api.types.is_numeric_dtype(results_df[c])]

with t1:
    pref = next((c for c in metric_cols if "f1" in c.lower()), metric_cols[0])
    metric = st.radio("Metric", metric_cols, index=metric_cols.index(pref), horizontal=True)
    d = results_df.rename(columns={"Noise (sigma)": "sigma"}).assign(value=results_df[metric])
    d["sel"] = d["Model"] == selected
    names = list(d["Model"].unique())
    pal = iter(PALETTE * 2)
    rng_ = [INK if n == selected else next(pal) for n in names]
    base = alt.Chart(d).encode(
        x=alt.X("sigma:Q", title="Noise level σ", axis=alt.Axis(values=noise_levels, grid=False)),
        y=alt.Y("value:Q", title=metric, scale=alt.Scale(zero=False)),
        color=alt.Color("Model:N", scale=alt.Scale(domain=names, range=rng_), legend=alt.Legend(orient="bottom", title=None)),
        strokeWidth=alt.condition(alt.datum.sel, alt.value(4), alt.value(1.8)),
        opacity=alt.condition(alt.datum.sel, alt.value(1), alt.value(.75)),
        tooltip=["Model:N", "sigma:Q", alt.Tooltip("value:Q", title=metric, format=".4f")])
    layers = [base.mark_line(point=True)]
    if metric == "Test Acc":
        layers.append(alt.Chart(pd.DataFrame({"y": [MAJORITY_ACC]})).mark_rule(color=BAD, strokeDash=[2, 3]).encode(y="y:Q"))
    now = alt.Chart(pd.DataFrame({"sigma": [sigma]})).mark_rule(strokeDash=[5, 4], color=INK, opacity=.6).encode(x="sigma:Q")
    chart = alt.layer(*layers, now).properties(height=380).configure(font="IBM Plex Sans") \
        .configure_axis(labelColor=MUTED, titleColor=INK, gridColor=GRID, domainColor=LINE) \
        .configure_legend(labelColor=INK, titleColor=INK) \
        .configure_view(strokeWidth=0).configure(background="rgba(0,0,0,0)")
    stretch(st.altair_chart, chart)
    st.caption("The thick navy line is the selected model. The dashed vertical line marks the current σ.")
    if metric == "Test Acc":
        st.caption(f"The red dotted line is the {MAJORITY_ACC:.1%} you would get by always predicting normal, because only 3.4% of "
                   "machines fail. Accuracy near that line says little, so F1-Score is the fairer metric here.")

with t2:
    view = st.radio("Show", ["Selected model across all σ", "All models at the current σ"], horizontal=True)
    tbl = (results_df[results_df["Model"] == selected] if view.startswith("Selected")
           else results_df[results_df["Noise (sigma)"] == sigma]).reset_index(drop=True)
    stretch(st.dataframe, tbl.round(4), hide_index=True)
    st.download_button("Download full results (CSV)", results_df.to_csv(index=False).encode("utf-8"),
                       file_name="fault_detection_results.csv", mime="text/csv")

with t3:
    st.markdown("Each reading is standardised with the training-set scaler, optionally perturbed with Gaussian noise, "
                "and then passed to the model.")
    stretch(st.dataframe, pd.DataFrame({"Sensor": feature_cols, "Raw": input_df.iloc[0].values, "Scaled (z)": scaled[0].round(3),
                                        "Noise": noise[0].round(3), "Final": final[0].round(3)}), hide_index=True)

H('<div class="foot">CSE3967 Machine Learning Project. Built with scikit-learn and Streamlit.</div>')
