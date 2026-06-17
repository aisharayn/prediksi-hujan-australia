"""
Will It Rain Tomorrow? — Dashboard Streamlit
Dibuat dari notebook EDA & Machine Learning di atas dataset WeatherAUS (BOM Australia).

Catatan: simulasi prediksi di bawah TIDAK menjalankan model Gradient Boosting yang
sesungguhnya (model itu hanya dilatih & dievaluasi di dalam notebook, tidak diekspor
sebagai file). Untuk dashboard ringan ini dipakai rumus regresi logistik sederhana
yang bobotnya diturunkan dari korelasi pada notebook -- cukup untuk menunjukkan arah
hubungan, tapi tidak seakurat model aslinya. Lihat bagian "Tentang Model Ini" di
bagian bawah dashboard untuk detail & metrik model yang sebenarnya.
"""

import math
import streamlit as st
import plotly.graph_objects as go

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="Will It Rain Tomorrow — Australia",
    page_icon="🌦️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# COLOR TOKENS — "cool sky -> warm coral" mood spectrum
# Dipakai konsisten di hero, gauge, kartu, dan chart.
# ============================================================
INK = "#1F2940"
MUTED = "#5C6B85"
SUNNY = (63, 169, 245)     # sky blue
PARTLY = (93, 207, 224)    # turquoise
CLOUDY = (159, 179, 217)   # periwinkle
RAINY = (255, 159, 102)    # warm orange
STORMY = (255, 107, 91)    # coral red
UP_HEX = "#FF6B5B"         # naik = menambah kemungkinan hujan
DOWN_HEX = "#22B8C4"       # turun = mengurangi kemungkinan hujan

SKY_STOPS = [
    (0.00, SUNNY), (0.15, SUNNY), (0.35, PARTLY),
    (0.55, CLOUDY), (0.78, RAINY), (1.00, STORMY),
]


def _lerp(a, b, t):
    return a + (b - a) * t


def _lerp_color(c1, c2, t):
    return tuple(round(_lerp(c1[i], c2[i], t)) for i in range(3))


def sky_color(p):
    for i in range(len(SKY_STOPS) - 1):
        p0, c0 = SKY_STOPS[i]
        p1, c1 = SKY_STOPS[i + 1]
        if p0 <= p <= p1:
            t = 0 if p1 == p0 else (p - p0) / (p1 - p0)
            return _lerp_color(c0, c1, t)
    return SKY_STOPS[-1][1]


def rgb_css(c):
    return f"rgb({c[0]},{c[1]},{c[2]})"


def hex_css(c):
    return "#{:02X}{:02X}{:02X}".format(*c)

# ============================================================
# STYLE
# ============================================================
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@700;800&family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {{ font-family: 'Inter', sans-serif; }}
.block-container {{ padding-top: 1.3rem; padding-bottom: 2.5rem; max-width: 1180px; }}
[data-testid="stAppViewContainer"] > .main {{
  background: linear-gradient(160deg, #F4FAFF 0%, #FBFBFF 45%, #FFF8F3 100%);
}}

.disp {{ font-family:'Poppins', sans-serif; }}

/* HERO */
.hero-banner{{
  border-radius: 28px; padding: 30px 36px 26px; margin-bottom: 24px; color: white;
  box-shadow: 0 18px 40px -14px rgba(31,41,64,0.30);
}}
.hero-emoji{{ font-size:50px; line-height:1; margin-bottom:8px; }}
.hero-title{{ font-family:'Poppins',sans-serif; font-weight:800; font-size:25px; margin:0; }}
.hero-sub{{ font-size:14px; opacity:0.92; margin-top:5px; font-weight:500; }}
.hero-badge{{
  display:inline-flex; align-items:center; gap:6px; margin-top:13px;
  background:rgba(255,255,255,0.24); padding:6px 14px; border-radius:100px;
  font-size:12.5px; font-weight:600;
}}

/* METRIC CARDS */
.mcard{{ border-radius:20px; padding:20px 22px; height:100%; box-shadow:0 10px 26px -10px rgba(31,41,64,0.14); }}
.mcard.white{{ background:#FFFFFF; }}
.mcard .m-eyebrow{{ font-size:11.5px; font-weight:700; letter-spacing:.06em; text-transform:uppercase; opacity:0.72; margin-bottom:8px; }}
.mcard .m-big{{ font-family:'Poppins',sans-serif; font-weight:800; font-size:36px; line-height:1; }}
.mcard .m-foot{{ font-size:13px; margin-top:7px; font-weight:600; opacity:0.88; }}
.mcard.tint{{ color:white; }}

.verdict-tag{{ display:inline-flex; align-items:center; gap:8px; padding:9px 16px; border-radius:100px; font-weight:700; font-size:14.5px; }}
.verdict-tag.rain{{ background:#FFE7E0; color:#D2452B; }}
.verdict-tag.dry{{ background:#E1F6FB; color:#0E7FAE; }}

/* SECTION HEADER */
.sec-head{{ display:flex; align-items:center; gap:10px; margin:8px 0 14px; }}
.sec-chip{{ width:34px; height:34px; border-radius:11px; display:flex; align-items:center; justify-content:center; font-size:17px; flex:0 0 auto; }}
.sec-title{{ font-family:'Poppins',sans-serif; font-weight:700; font-size:17px; color:{INK}; margin:0; }}

/* GENERIC PANEL */
.panel{{ background:#FFFFFF; border-radius:20px; padding:20px 22px; box-shadow:0 8px 24px -10px rgba(31,41,64,0.10); height:100%; }}

/* INPUT CHIPS */
.chip-grid{{ display:grid; grid-template-columns:1fr 1fr; gap:10px; }}
.chip{{ background:#F3F8FF; border-radius:14px; padding:11px 13px; display:flex; align-items:center; gap:10px; }}
.chip .c-ico{{ font-size:19px; }}
.chip .c-label{{ font-size:10.5px; font-weight:600; color:{MUTED}; text-transform:uppercase; letter-spacing:.03em; }}
.chip .c-value{{ font-size:14.5px; font-weight:700; color:{INK}; }}

/* STAT CHIPS */
.stat-chip{{ background:#FFFFFF; border-radius:16px; padding:16px 18px; text-align:center; box-shadow:0 8px 20px -10px rgba(31,41,64,0.12); }}
.stat-chip .s-num{{ font-family:'Poppins',sans-serif; font-weight:800; font-size:23px; color:{INK}; }}
.stat-chip .s-lab{{ font-size:11.5px; color:{MUTED}; margin-top:3px; font-weight:600; }}

.disclaimer-box{{
  background:#FFF6E5; border-left:4px solid #FFB627; padding:14px 16px;
  border-radius:12px; font-size:13.3px; line-height:1.6; color:#6B4A1E;
}}
hr{{ margin: 1.5rem 0; opacity:0.12; }}
</style>
""", unsafe_allow_html=True)

# ============================================================
# DATA — diambil langsung dari notebook
# ============================================================
CITIES = [
    {"id": "Albury", "label": "Albury", "coastal": False},
    {"id": "BadgerysCreek", "label": "Badgerys Creek", "coastal": False},
    {"id": "Cobar", "label": "Cobar", "coastal": False},
    {"id": "CoffsHarbour", "label": "Coffs Harbour", "coastal": False},
    {"id": "Moree", "label": "Moree", "coastal": False},
    {"id": "Newcastle", "label": "Newcastle", "coastal": True},
    {"id": "NorahHead", "label": "Norah Head", "coastal": False},
    {"id": "NorfolkIsland", "label": "Norfolk Island", "coastal": False},
    {"id": "Penrith", "label": "Penrith", "coastal": False},
    {"id": "Richmond", "label": "Richmond", "coastal": False},
    {"id": "Sydney", "label": "Sydney", "coastal": True},
    {"id": "SydneyAirport", "label": "Sydney Airport", "coastal": False},
    {"id": "WaggaWagga", "label": "Wagga Wagga", "coastal": False},
    {"id": "Williamtown", "label": "Williamtown", "coastal": False},
    {"id": "Wollongong", "label": "Wollongong", "coastal": True},
    {"id": "Canberra", "label": "Canberra", "coastal": False},
    {"id": "Tuggeranong", "label": "Tuggeranong", "coastal": False},
    {"id": "MountGinini", "label": "Mount Ginini", "coastal": False},
    {"id": "Ballarat", "label": "Ballarat", "coastal": False},
    {"id": "Bendigo", "label": "Bendigo", "coastal": False},
    {"id": "Sale", "label": "Sale", "coastal": False},
    {"id": "MelbourneAirport", "label": "Melbourne Airport", "coastal": False},
    {"id": "Melbourne", "label": "Melbourne", "coastal": True},
    {"id": "Mildura", "label": "Mildura", "coastal": False},
    {"id": "Nhil", "label": "Nhil", "coastal": False},
    {"id": "Portland", "label": "Portland", "coastal": False, "note": "Curah hujan tertinggi di dataset (>35%)"},
    {"id": "Watsonia", "label": "Watsonia", "coastal": False},
    {"id": "Dartmoor", "label": "Dartmoor", "coastal": False},
    {"id": "Brisbane", "label": "Brisbane", "coastal": True},
    {"id": "Cairns", "label": "Cairns", "coastal": True, "note": "Curah hujan tertinggi di dataset (>35%)"},
    {"id": "GoldCoast", "label": "Gold Coast", "coastal": True},
    {"id": "Townsville", "label": "Townsville", "coastal": True},
    {"id": "Adelaide", "label": "Adelaide", "coastal": True},
    {"id": "MountGambier", "label": "Mount Gambier", "coastal": False},
    {"id": "Nuriootpa", "label": "Nuriootpa", "coastal": False},
    {"id": "Woomera", "label": "Woomera", "coastal": False, "note": "Salah satu wilayah paling kering di Australia"},
    {"id": "Albany", "label": "Albany", "coastal": True},
    {"id": "Witchcliffe", "label": "Witchcliffe", "coastal": False},
    {"id": "PearceRAAF", "label": "Pearce RAAF", "coastal": False},
    {"id": "PerthAirport", "label": "Perth Airport", "coastal": False},
    {"id": "Perth", "label": "Perth", "coastal": True},
    {"id": "SalmonGums", "label": "Salmon Gums", "coastal": False},
    {"id": "Walpole", "label": "Walpole", "coastal": False},
    {"id": "Hobart", "label": "Hobart", "coastal": True},
    {"id": "Launceston", "label": "Launceston", "coastal": False},
    {"id": "AliceSprings", "label": "Alice Springs", "coastal": False, "note": "Salah satu wilayah paling kering di Australia"},
    {"id": "Darwin", "label": "Darwin", "coastal": True},
    {"id": "Katherine", "label": "Katherine", "coastal": False},
    {"id": "Uluru", "label": "Uluru", "coastal": False, "note": "Salah satu wilayah paling kering di Australia"},
]
CITY_BY_ID = {c["id"]: c for c in CITIES}

CORRELATIONS = [
    {"name": "Humidity3pm", "sub": "Kelembapan 3 sore", "r": 0.433},
    {"name": "Sunshine", "sub": "Lama sinar matahari", "r": -0.322},
    {"name": "Cloud3pm", "sub": "Tutupan awan 3 sore", "r": 0.298},
    {"name": "Humidity9am", "sub": "Kelembapan 9 pagi", "r": 0.251},
    {"name": "Cloud9am", "sub": "Tutupan awan 9 pagi", "r": 0.250},
    {"name": "Rainfall", "sub": "Curah hujan hari ini", "r": 0.234},
    {"name": "Pressure9am", "sub": "Tekanan udara 9 pagi", "r": -0.231},
    {"name": "WindGustSpeed", "sub": "Kecepatan hembusan angin", "r": 0.220},
]

MODELS = [
    {"name": "Logistic Regression", "sub": "baseline", "auc": 0.8625, "color": "#BFD7FF"},
    {"name": "Random Forest", "sub": "", "auc": 0.8822, "color": "#5DCFE0"},
    {"name": "Gradient Boosting", "sub": "model terbaik", "auc": 0.8854, "color": "#FF6B5B"},
]

# ============================================================
# PREDICTION MODEL (educational approximation — lihat disclaimer)
# ============================================================
MEANS = {"hum9": 68.9, "hum3": 51.5, "sun": 7.6, "cloud3": 4.5, "press9": 1017.6, "wind": 39.9, "rain": 2.3}
STDS  = {"hum9": 19.0, "hum3": 20.8, "sun": 3.8, "cloud3": 2.7, "press9": 7.1,  "wind": 13.6, "rain": 8.5}
W     = {"hum9": 0.42, "hum3": 1.35, "sun": -0.75, "cloud3": 0.75, "press9": -0.5, "wind": 0.4, "rain": 0.4, "coastal": 0.18}
B0 = math.log(0.219 / 0.781)


def sigmoid(z):
    z = max(-6, min(6, z))
    return 1 / (1 + math.exp(-z))


def z_terms(s):
    return {
        "hum9": W["hum9"] * (s["hum9"] - MEANS["hum9"]) / STDS["hum9"],
        "hum3": W["hum3"] * (s["hum3"] - MEANS["hum3"]) / STDS["hum3"],
        "sun": W["sun"] * (s["sun"] - MEANS["sun"]) / STDS["sun"],
        "cloud3": W["cloud3"] * (s["cloud3"] - MEANS["cloud3"]) / STDS["cloud3"],
        "press9": W["press9"] * (s["press9"] - MEANS["press9"]) / STDS["press9"],
        "wind": W["wind"] * (s["wind"] - MEANS["wind"]) / STDS["wind"],
        "rain": W["rain"] * (math.log1p(min(s["rain"], 50)) - math.log1p(MEANS["rain"])) / math.log1p(STDS["rain"]),
        "coastal": W["coastal"] * (1 if s["coastal"] else 0),
    }


def predict_prob(s):
    t = z_terms(s)
    z = B0 + sum(t.values())
    return sigmoid(z)


def condition_from_prob(p):
    if p < 0.15:
        return "sunny", "Cerah", "☀️"
    if p < 0.35:
        return "partly", "Sebagian Berawan", "🌤️"
    if p < 0.55:
        return "cloudy", "Berawan", "☁️"
    if p < 0.78:
        return "rain", "Kemungkinan Hujan", "🌧️"
    return "storm", "Hujan Lebat Diperkirakan", "⛈️"


FACTOR_META = {
    "hum3":   {"label": "Kelembapan 3 Sore", "ico": "💧", "fmt": lambda v: f"{v:.0f}%"},
    "hum9":   {"label": "Kelembapan 9 Pagi", "ico": "💧", "fmt": lambda v: f"{v:.0f}%"},
    "sun":    {"label": "Sinar Matahari", "ico": "☀️", "fmt": lambda v: f"{v:.1f} jam"},
    "cloud3": {"label": "Tutupan Awan 3 Sore", "ico": "☁️", "fmt": lambda v: f"{v:.0f}/8 okta"},
    "press9": {"label": "Tekanan Udara 9 Pagi", "ico": "📊", "fmt": lambda v: f"{v:.1f} hPa"},
    "wind":   {"label": "Hembusan Angin", "ico": "🌬️", "fmt": lambda v: f"{v:.0f} km/j"},
    "rain":   {"label": "Hujan Hari Ini", "ico": "🌦️", "fmt": lambda v: f"{v:.1f} mm"},
    "coastal": {"label": "Kota Pesisir", "ico": "🌊", "fmt": lambda v: "Ya" if v else "Tidak"},
}

PRESETS = {
    "rata":  {"label": "☁️ Rata-rata",   "vals": {"hum9": 69, "hum3": 52, "sun": 7.6, "cloud3": 5, "press9": 1018.0, "wind": 40, "rain": 2.0}},
    "cerah": {"label": "☀️ Hari Cerah",  "vals": {"hum9": 30, "hum3": 20, "sun": 12.0, "cloud3": 1, "press9": 1026.0, "wind": 15, "rain": 0.0}},
    "awan":  {"label": "🌥️ Berawan",     "vals": {"hum9": 60, "hum3": 56, "sun": 5.0, "cloud3": 5, "press9": 1016.0, "wind": 28, "rain": 0.0}},
    "badai": {"label": "⛈️ Hujan/Badai", "vals": {"hum9": 88, "hum3": 90, "sun": 1.0, "cloud3": 8, "press9": 1003.0, "wind": 65, "rain": 15.0}},
}

# ============================================================
# SESSION STATE INIT
# ============================================================
for k, v in PRESETS["rata"]["vals"].items():
    st.session_state.setdefault(k, v)
st.session_state.setdefault("city", "Sydney")
st.session_state.setdefault("active_preset", "rata")


def apply_preset(name):
    for k, v in PRESETS[name]["vals"].items():
        st.session_state[k] = v
    st.session_state["active_preset"] = name


# ============================================================
# SIDEBAR — CONTROLS
# ============================================================
with st.sidebar:
    st.markdown("### ⚙️ Atur Kondisi Cuaca")

    city_id = st.selectbox(
        "Kota",
        options=[c["id"] for c in CITIES],
        format_func=lambda cid: CITY_BY_ID[cid]["label"],
        key="city",
    )

    st.markdown("**Skenario cepat**")
    p_cols = st.columns(2)
    preset_keys = list(PRESETS.keys())
    for i, pk in enumerate(preset_keys):
        with p_cols[i % 2]:
            st.button(
                PRESETS[pk]["label"],
                key=f"btn_{pk}",
                on_click=apply_preset,
                args=(pk,),
                width="stretch",
                type="primary" if st.session_state["active_preset"] == pk else "secondary",
            )

    st.markdown("---")
    st.slider("Kelembapan 3 Sore (%)", 0, 100, key="hum3")
    st.slider("Kelembapan 9 Pagi (%)", 0, 100, key="hum9")
    st.slider("Sinar Matahari (jam)", 0.0, 14.0, step=0.1, key="sun")
    st.slider("Tutupan Awan 3 Sore (okta)", 0, 8, key="cloud3")
    st.slider("Tekanan Udara 9 Pagi (hPa)", 995.0, 1035.0, step=0.5, key="press9")
    st.slider("Hembusan Angin (km/j)", 0, 100, key="wind")
    st.slider("Curah Hujan Hari Ini (mm)", 0.0, 50.0, step=0.5, key="rain")

    st.markdown("---")
    st.caption(
        "Geser parameter di atas atau pilih skenario cepat untuk melihat "
        "prediksi berubah secara langsung di panel utama."
    )

# ============================================================
# COMPUTE STATE
# ============================================================
city = CITY_BY_ID[city_id]
state = {
    "hum3": st.session_state["hum3"], "hum9": st.session_state["hum9"],
    "sun": st.session_state["sun"], "cloud3": st.session_state["cloud3"],
    "press9": st.session_state["press9"], "wind": st.session_state["wind"],
    "rain": st.session_state["rain"], "coastal": city["coastal"],
}
prob = predict_prob(state)
cond_key, cond_label, cond_emoji = condition_from_prob(prob)
cond_rgb = sky_color(prob)
cond_hex = hex_css(cond_rgb)
is_rain = prob >= 0.5

# hero gradient: lighter tint -> slightly deeper tint of the same mood color
hero_light = _lerp_color(cond_rgb, (255, 255, 255), 0.16)
hero_deep = _lerp_color(sky_color(min(1.0, prob + 0.12)), (0, 0, 0), 0.06)
hero_gradient = f"linear-gradient(135deg, {rgb_css(hero_light)} 0%, {rgb_css(hero_deep)} 100%)"

# ============================================================
# HERO BANNER
# ============================================================
note_html = f"<div class='city-note' style='display:inline-block;margin-top:10px;padding:5px 12px;border-radius:100px;background:rgba(255,255,255,0.22);color:white;font-size:12px;font-weight:600;'>📍 {city['note']}</div>" if city.get("note") else ""

st.markdown(f"""
<div class="hero-banner" style="background:{hero_gradient};">
  <div class="hero-emoji">{cond_emoji}</div>
  <p class="hero-title">{city['label']} — {cond_label}</p>
  <p class="hero-sub">Prediksi untuk besok &nbsp;•&nbsp; Will It Rain Tomorrow?</p>
  <span class="hero-badge">🎯 Probabilitas hujan: {prob*100:.0f}%</span>
  {note_html}
</div>
""", unsafe_allow_html=True)

# ============================================================
# TOP METRIC ROW
# ============================================================
c1, c2, c3 = st.columns([1.05, 1.05, 1.6])

with c1:
    tint = f"linear-gradient(150deg, {hex_css(RAINY)}, {hex_css(STORMY)})" if is_rain else f"linear-gradient(150deg, {hex_css(SUNNY)}, {hex_css(PARTLY)})"
    st.markdown(f"""
    <div class="mcard tint" style="background:{tint};">
        <div class="m-eyebrow">Probabilitas Hujan Besok</div>
        <div class="m-big">{prob*100:.0f}%</div>
        <div class="m-foot">{cond_emoji} {cond_label}</div>
    </div>
    """, unsafe_allow_html=True)

with c2:
    tag_cls = "rain" if is_rain else "dry"
    tag_text = "🌧️ Hujan" if is_rain else "🌤️ Tidak Hujan"
    st.markdown(f"""
    <div class="mcard white">
        <div class="m-eyebrow" style="color:{MUTED};">Prediksi Akhir</div>
        <div style="margin-top:4px;"><span class="verdict-tag {tag_cls}">{tag_text}</span></div>
        <div class="m-foot" style="color:{MUTED};">Ambang klasifikasi: 50%</div>
    </div>
    """, unsafe_allow_html=True)

with c3:
    gauge = go.Figure(go.Indicator(
        mode="gauge+number",
        value=prob * 100,
        number={"suffix": "%", "font": {"size": 32, "family": "Poppins, sans-serif", "color": INK}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": MUTED},
            "bar": {"color": cond_hex, "thickness": 0.35},
            "bgcolor": "white",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 15], "color": hex_css(_lerp_color(SUNNY, (255, 255, 255), 0.55))},
                {"range": [15, 35], "color": hex_css(_lerp_color(PARTLY, (255, 255, 255), 0.45))},
                {"range": [35, 55], "color": hex_css(_lerp_color(CLOUDY, (255, 255, 255), 0.35))},
                {"range": [55, 78], "color": hex_css(_lerp_color(RAINY, (255, 255, 255), 0.30))},
                {"range": [78, 100], "color": hex_css(_lerp_color(STORMY, (255, 255, 255), 0.25))},
            ],
            "threshold": {"line": {"color": INK, "width": 3}, "thickness": 0.8, "value": 50},
        },
    ))
    gauge.update_layout(
        height=150, margin=dict(l=24, r=24, t=14, b=4),
        paper_bgcolor="rgba(0,0,0,0)", font=dict(family="Inter, sans-serif", color=INK),
    )
    st.plotly_chart(gauge, width="stretch", config={"displayModeBar": False})

st.markdown("<div style='height:6px;'></div>", unsafe_allow_html=True)

# ============================================================
# FACTOR CONTRIBUTION + INPUT SUMMARY
# ============================================================
left, right = st.columns([1.35, 1])

with left:
    st.markdown(
        f"""<div class="sec-head"><div class="sec-chip" style="background:#FFE7E0;">📈</div>
        <p class="sec-title">Apa yang mempengaruhi prediksi ini</p></div>""",
        unsafe_allow_html=True,
    )
    terms = z_terms(state)
    items = sorted(terms.items(), key=lambda kv: abs(kv[1]), reverse=True)
    labels = [FACTOR_META[k]["label"] for k, _ in items]
    hovers = [f"{FACTOR_META[k]['label']}: {FACTOR_META[k]['fmt'](state[k])}" for k, _ in items]
    values = [v for _, v in items]
    colors = [UP_HEX if v >= 0 else DOWN_HEX for v in values]

    fig = go.Figure(go.Bar(
        x=values, y=labels, orientation="h",
        marker=dict(color=colors, cornerradius=8),
        text=[f"{'+' if v >= 0 else ''}{v:.2f}" for v in values],
        textposition="outside",
        textfont=dict(color=INK, size=12),
        cliponaxis=False,
        customdata=hovers,
        hovertemplate="%{customdata}<br>Kontribusi: %{x:+.2f}<extra></extra>",
    ))
    span = max(0.6, max(abs(v) for v in values) * 1.35)
    fig.update_layout(
        height=380, margin=dict(l=150, r=40, t=10, b=36),
        xaxis=dict(title="Kontribusi ke skor (kanan = menambah kemungkinan hujan)",
                   range=[-span, span], gridcolor="#EEF2F8", zerolinecolor="#D6DEEA", zerolinewidth=2),
        yaxis=dict(autorange="reversed", automargin=True),
        bargap=0.35,
        showlegend=False, plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color=INK, size=12.5),
    )
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

with right:
    st.markdown(
        f"""<div class="sec-head"><div class="sec-chip" style="background:#E1F6FB;">🧊</div>
        <p class="sec-title">Kondisi saat ini</p></div>""",
        unsafe_allow_html=True,
    )
    chip_keys = ["hum3", "hum9", "sun", "cloud3", "press9", "wind", "rain", "coastal"]
    chips_html = "".join(
        f"""<div class="chip">
              <div class="c-ico">{FACTOR_META[k]['ico']}</div>
              <div>
                <div class="c-label">{FACTOR_META[k]['label']}</div>
                <div class="c-value">{FACTOR_META[k]['fmt'](state[k])}</div>
              </div>
            </div>"""
        for k in chip_keys
    )
    st.markdown(f"""<div class="panel"><div class="chip-grid">{chips_html}</div></div>""", unsafe_allow_html=True)

st.markdown("<div style='height:6px;'></div>", unsafe_allow_html=True)

# ============================================================
# MODEL COMPARISON + CORRELATION
# ============================================================
mc1, mc2 = st.columns(2)

with mc1:
    st.markdown(
        f"""<div class="sec-head"><div class="sec-chip" style="background:#FFF1D6;">🏆</div>
        <p class="sec-title">Perbandingan model (dari notebook)</p></div>""",
        unsafe_allow_html=True,
    )
    fig_m = go.Figure(go.Bar(
        x=[m["auc"] for m in MODELS],
        y=[m["name"] for m in MODELS],
        orientation="h",
        marker=dict(color=[m["color"] for m in MODELS], cornerradius=10),
        text=[f"{m['auc']:.4f}  {('· ' + m['sub']) if m['sub'] else ''}" for m in MODELS],
        textposition="outside",
        textfont=dict(color=INK, size=12.5),
        cliponaxis=False,
    ))
    fig_m.update_layout(
        height=300, margin=dict(l=160, r=20, t=10, b=40),
        xaxis=dict(range=[0.80, 0.95], title="ROC-AUC (5-fold CV)", gridcolor="#EEF2F8"),
        yaxis=dict(autorange="reversed", automargin=True),
        bargap=0.45,
        showlegend=False, plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color=INK, size=12.5),
    )
    st.plotly_chart(fig_m, width="stretch", config={"displayModeBar": False})

with mc2:
    st.markdown(
        f"""<div class="sec-head"><div class="sec-chip" style="background:#E7F3FF;">🔗</div>
        <p class="sec-title">Korelasi fitur dengan hujan besok</p></div>""",
        unsafe_allow_html=True,
    )
    fig_c = go.Figure(go.Bar(
        x=[c["r"] for c in CORRELATIONS],
        y=[c["name"] for c in CORRELATIONS],
        orientation="h",
        marker=dict(color=[UP_HEX if c["r"] >= 0 else DOWN_HEX for c in CORRELATIONS], cornerradius=8),
        text=[f"{c['r']:+.3f}" for c in CORRELATIONS],
        textposition="outside",
        textfont=dict(color=INK, size=12),
        cliponaxis=False,
        customdata=[c["sub"] for c in CORRELATIONS],
        hovertemplate="%{y} — %{customdata}<br>r = %{x:+.3f}<extra></extra>",
    ))
    fig_c.update_layout(
        height=300, margin=dict(l=130, r=30, t=10, b=40),
        xaxis=dict(range=[-0.55, 0.55], title="Koefisien korelasi Pearson", gridcolor="#EEF2F8",
                   zerolinecolor="#D6DEEA", zerolinewidth=2),
        yaxis=dict(autorange="reversed", automargin=True),
        bargap=0.3,
        showlegend=False, plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color=INK, size=12.5),
    )
    st.plotly_chart(fig_c, width="stretch", config={"displayModeBar": False})

st.markdown("<div style='height:6px;'></div>", unsafe_allow_html=True)

# ============================================================
# ABOUT
# ============================================================
st.markdown(
    f"""<div class="sec-head"><div class="sec-chip" style="background:#F1E9FF;">ℹ️</div>
    <p class="sec-title">Tentang model ini</p></div>""",
    unsafe_allow_html=True,
)

a1, a2, a3 = st.columns(3)
stats = [("145.460", "baris data"), ("21,9%", "hari hujan"), ("0,885", "AUC terbaik")]
for col, (num, lab) in zip([a1, a2, a3], stats):
    with col:
        st.markdown(f"""<div class="stat-chip"><div class="s-num">{num}</div><div class="s-lab">{lab}</div></div>""", unsafe_allow_html=True)

st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)

st.markdown(
    """
Notebook aslinya melatih tiga model untuk memprediksi **RainTomorrow** dari data harian
Biro Meteorologi Australia (49 lokasi), lalu mengevaluasinya dengan 5-fold Stratified
Cross Validation karena kelas datanya tidak seimbang (78,1% tidak hujan vs 21,9% hujan).
Model terbaik (Gradient Boosting) diuji pada data hold-out dan menghasilkan **ROC-AUC 0,884**,
**F1-Score 0,614**, dengan recall 52% dan precision 74% untuk kelas "hujan" — wajar mengingat
kelasnya minoritas.
"""
)

st.markdown(
    """
<div class="disclaimer-box">
<b>Catatan jujur:</b> dashboard interaktif di atas <b>bukan</b> menjalankan model Gradient
Boosting yang sesungguhnya (model itu hanya dilatih &amp; dievaluasi di dalam notebook,
tidak diekspor sebagai file). Untuk demo ringan ini dipakai rumus regresi logistik sederhana
yang bobotnya diturunkan dari korelasi pada notebook — cukup untuk menunjukkan arah hubungan,
tapi tidak seakurat model aslinya. Untuk produksi sungguhan, ekspor model dengan
joblib/ONNX (<code>joblib.dump(model, "model.pkl")</code>) lalu muat kembali di sini dengan
<code>joblib.load()</code> untuk prediksi yang benar-benar memakai model terlatih.
</div>
""",
    unsafe_allow_html=True,
)

st.caption(
    "Dibuat dari notebook \"Will It Rain Tomorrow in Australia?\" — EDA & Machine Learning "
    "di atas dataset WeatherAUS (BOM). Bukan prakiraan cuaca resmi."
)
