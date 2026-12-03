# =====================================================================
#  AMES PRICE ANOMALY RADAR  -  Streamlit front-end
#  Real Estate Price Anomaly Detection through Predictive Modelling
#  and Market Segmentation (BITS Pilani Dubai Campus)
# =====================================================================
import os, time, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from sklearn.model_selection import train_test_split, KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.linear_model import Ridge
from sklearn.ensemble import GradientBoostingRegressor, IsolationForest
from sklearn.neighbors import NearestNeighbors, LocalOutlierFactor
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, silhouette_score

SEED = 42
URL = "https://jse.amstat.org/v19n3/decock/AmesHousing.txt"
LOCAL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "AmesHousing.txt")

st.set_page_config(page_title="Ames Price Anomaly Radar", page_icon="🏠", layout="wide", initial_sidebar_state="expanded")

# ----------------------------------------------------------------- styling
st.markdown("""
<style>
.block-container {padding-top: 1.2rem; max-width: 1450px;}
.hero {background: linear-gradient(120deg,#5B3DF5 0%,#8E54E9 45%,#00C9A7 100%); padding: 26px 32px; border-radius: 20px;
       box-shadow: 0 10px 40px rgba(91,61,245,.35); margin-bottom: 18px;}
.hero h1 {color:#fff; font-size: 2.1rem; margin:0; font-weight:800; letter-spacing:-.5px;}
.hero p {color:rgba(255,255,255,.92); margin:6px 0 0 0; font-size:1.02rem;}
.kpi {background: linear-gradient(145deg,#1A2347,#141B34); border:1px solid rgba(124,92,255,.35); border-radius:16px; padding:16px 18px;
      box-shadow: 0 4px 18px rgba(0,0,0,.35); transition: transform .2s;}
.kpi:hover {transform: translateY(-4px); border-color:#00C9A7;}
.kpi .lab {font-size:.78rem; text-transform:uppercase; letter-spacing:1.2px; color:#9AA6D1;}
.kpi .val {font-size:1.85rem; font-weight:800; color:#fff; line-height:1.15;}
.kpi .sub {font-size:.8rem; color:#00C9A7;}
.pill {display:inline-block; padding:4px 12px; border-radius:999px; font-size:.82rem; font-weight:700; margin-right:6px;}
.pill.red {background:rgba(255,75,92,.18); color:#FF6B7A; border:1px solid #FF4B5C;}
.pill.green {background:rgba(0,201,167,.15); color:#00E0BB; border:1px solid #00C9A7;}
.pill.amber {background:rgba(255,184,0,.15); color:#FFC933; border:1px solid #FFB800;}
.pill.blue {background:rgba(91,140,255,.15); color:#8FB0FF; border:1px solid #5B8CFF;}
.card {background:#141B34; border:1px solid rgba(255,255,255,.07); border-radius:16px; padding:18px 20px; margin-bottom:12px;}
.disclaimer {background:rgba(255,184,0,.08); border-left:4px solid #FFB800; padding:10px 14px; border-radius:8px; font-size:.88rem; color:#FFD66B;}
div[data-testid="stTabs"] button {font-weight:700; font-size:1rem;}
section[data-testid="stSidebar"] {background: linear-gradient(180deg,#10162E,#0B1020);}
</style>
""", unsafe_allow_html=True)

COLORS = {"Not flagged": "#4B5578", "Both residual flags": "#FF4B5C", "Global only": "#FFB800",
          "Segment only": "#5B8CFF", "Isolation Forest only": "#00C9A7"}
PLOT = dict(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#E8ECF8"))

def show(fig, height=None):
    if height: fig.update_layout(height=height)
    fig.update_layout(**PLOT, margin=dict(l=10, r=10, t=50, b=10))
    try: st.plotly_chart(fig, width="stretch")
    except TypeError: st.plotly_chart(fig, use_container_width=True)

def table(df, height=None):
    kw = {"height": height} if height else {}
    try: st.dataframe(df, width="stretch", **kw)
    except TypeError: st.dataframe(df, use_container_width=True, **kw)

def kpi(col, label, value, sub=""):
    col.markdown(f'<div class="kpi"><div class="lab">{label}</div><div class="val">{value}</div><div class="sub">{sub}</div></div>', unsafe_allow_html=True)

# ----------------------------------------------------------------- data + features
NONE_COLS = ["Alley", "Bsmt Qual", "Bsmt Cond", "Bsmt Exposure", "BsmtFin Type 1", "BsmtFin Type 2", "Fireplace Qu", "Garage Type",
             "Garage Finish", "Garage Qual", "Garage Cond", "Pool QC", "Fence", "Misc Feature"]
ZERO_COLS = ["Mas Vnr Area", "BsmtFin SF 1", "BsmtFin SF 2", "Bsmt Unf SF", "Total Bsmt SF", "Bsmt Full Bath", "Bsmt Half Bath", "Garage Cars", "Garage Area"]
QUAL = {"None": 0, "Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5}
ORD = {c: QUAL for c in ["Exter Qual", "Exter Cond", "Bsmt Qual", "Bsmt Cond", "Heating QC", "Kitchen Qual", "Fireplace Qu", "Garage Qual", "Garage Cond", "Pool QC"]}
ORD.update({"Bsmt Exposure": {"None": 0, "No": 1, "Mn": 2, "Av": 3, "Gd": 4},
            "BsmtFin Type 1": {"None": 0, "Unf": 1, "LwQ": 2, "Rec": 3, "BLQ": 4, "ALQ": 5, "GLQ": 6},
            "BsmtFin Type 2": {"None": 0, "Unf": 1, "LwQ": 2, "Rec": 3, "BLQ": 4, "ALQ": 5, "GLQ": 6},
            "Garage Finish": {"None": 0, "Unf": 1, "RFn": 2, "Fin": 3}, "Lot Shape": {"IR3": 1, "IR2": 2, "IR1": 3, "Reg": 4},
            "Land Slope": {"Sev": 1, "Mod": 2, "Gtl": 3}, "Paved Drive": {"N": 0, "P": 1, "Y": 2}, "Central Air": {"N": 0, "Y": 1},
            "Functional": {"Sal": 1, "Sev": 2, "Maj2": 3, "Maj1": 4, "Mod": 5, "Min2": 6, "Min1": 7, "Typ": 8}})
CLU_NUM = ["Total SF", "Overall Qual", "Overall Cond", "House Age", "Years Since Remod", "Lot Area", "Gr Liv Area",
           "Total Bath", "Bedroom AbvGr", "TotRms AbvGrd", "Garage Cars"]

def load_raw():
    kw = dict(sep="\t", keep_default_na=False, na_values=["NA", ""])
    if os.path.exists(LOCAL):
        return pd.read_csv(LOCAL, **kw), "local file"
    return pd.read_csv(URL, storage_options={"User-Agent": "Mozilla/5.0"}, **kw), "UCI/JSE URL"

def engineer(raw):
    df = raw.drop_duplicates(subset=[c for c in raw.columns if c != "Order"]).set_index("Order")
    for c in NONE_COLS: df[c] = df[c].fillna("None")
    for c in ZERO_COLS: df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
    df["Lot Frontage"] = pd.to_numeric(df["Lot Frontage"], errors="coerce")
    df["House Age"] = (df["Yr Sold"] - df["Year Built"]).clip(lower=0)
    df["Years Since Remod"] = (df["Yr Sold"] - df["Year Remod/Add"]).clip(lower=0)
    df["Total SF"] = df["Total Bsmt SF"] + df["1st Flr SF"] + df["2nd Flr SF"]
    df["Total Bath"] = df["Full Bath"] + .5 * df["Half Bath"] + df["Bsmt Full Bath"] + .5 * df["Bsmt Half Bath"]
    df["Total Porch SF"] = df["Open Porch SF"] + df["Enclosed Porch"] + df["3Ssn Porch"] + df["Screen Porch"]
    df["Has Garage"] = (df["Garage Type"] != "None").astype(int)
    df["Has Basement"] = (df["Total Bsmt SF"] > 0).astype(int)
    df["Has Pool"] = (df["Pool Area"] > 0).astype(int)
    df["Has Fireplace"] = (df["Fireplaces"] > 0).astype(int)
    df["Was Remodeled"] = (df["Year Remod/Add"] != df["Year Built"]).astype(int)
    df["Has 2nd Floor"] = (df["2nd Flr SF"] > 0).astype(int)
    for c, m in ORD.items(): df[c] = df[c].map(m)
    df["MS SubClass"] = df["MS SubClass"].astype(str); df["Mo Sold"] = df["Mo Sold"].astype(str)
    return df.drop(columns=["PID", "Garage Yr Blt"])

def mad_stats(r):
    med = np.median(r); return med, 1.4826 * np.median(np.abs(r - med))

def metrics(yt, yp):
    a, b = np.expm1(yt), np.expm1(yp)
    return {"MAE ($)": mean_absolute_error(a, b), "RMSE ($)": float(np.sqrt(mean_squared_error(a, b))),
            "RMSE (log)": float(np.sqrt(mean_squared_error(yt, yp))), "R2 (log)": r2_score(yt, yp)}

@st.cache_resource(show_spinner=False)
def build():
    raw, source = load_raw()
    df = engineer(raw)
    y = np.log1p(df["SalePrice"]); meta = df[["Sale Condition", "Sale Type", "SalePrice"]]
    X = df.drop(columns=["SalePrice", "Sale Condition", "Sale Type"])
    bands = pd.qcut(df["SalePrice"], 5, labels=False)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, random_state=SEED, stratify=bands)
    lf_med, lf_glob = Xtr.groupby("Neighborhood")["Lot Frontage"].median(), Xtr["Lot Frontage"].median()
    fill = lambda A: A.assign(**{"Lot Frontage": A["Lot Frontage"].fillna(A["Neighborhood"].map(lf_med)).fillna(lf_glob)})
    Xtr, Xte = fill(Xtr), fill(Xte)

    num = Xtr.select_dtypes(include="number").columns.tolist(); cat = [c for c in Xtr.columns if c not in num]
    sk = Xtr[num].skew()
    skewed = [c for c in num if abs(sk[c]) > .75 and Xtr[c].min() >= 0 and Xtr[c].nunique() > 10]
    normal = [c for c in num if c not in skewed]
    def prep():
        return ColumnTransformer([
            ("skew", Pipeline([("i", SimpleImputer(strategy="median")), ("l", FunctionTransformer(np.log1p, feature_names_out="one-to-one")), ("s", StandardScaler())]), skewed),
            ("num", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]), normal),
            ("cat", Pipeline([("i", SimpleImputer(strategy="most_frequent")),
                              ("o", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10, sparse_output=False))]), cat)])

    kf = KFold(5, shuffle=True, random_state=SEED)
    cands = {"Ridge": Ridge(alpha=10),
             "Gradient Boosting": GradientBoostingRegressor(n_estimators=350, learning_rate=.05, max_depth=3, subsample=.8, max_features=.5, random_state=SEED)}
    cv_rows, oofs = [], {}
    for n, est in cands.items():
        oofs[n] = cross_val_predict(Pipeline([("prep", prep()), ("model", est)]), Xtr, ytr, cv=kf)
        cv_rows.append({"Model": n, **metrics(ytr.values, oofs[n])})
    base_med = np.expm1(ytr).groupby(Xtr["Neighborhood"]).median()
    base_te = np.log1p(Xte["Neighborhood"].map(base_med).fillna(np.expm1(ytr).median()).values)
    cv_df = pd.DataFrame(cv_rows).set_index("Model")
    best_name = cv_df["RMSE (log)"].idxmin()
    best = Pipeline([("prep", prep()), ("model", cands[best_name])]).fit(Xtr, ytr)
    pred_te = best.predict(Xte)
    test_m = {"Baseline (neighbourhood median)": metrics(yte.values, base_te), f"{best_name} (final)": metrics(yte.values, pred_te)}

    # clustering (no price)
    top_nb = Xtr["Neighborhood"].value_counts().head(5).index.tolist()
    def cframe(A):
        F = A[CLU_NUM].copy(); F["Lot Area"] = np.log1p(F["Lot Area"])
        for nb in top_nb: F["NB_" + nb] = (A["Neighborhood"] == nb).astype(int)
        return F
    sc = StandardScaler().fit(cframe(Xtr)); pca = PCA(n_components=.9, random_state=SEED).fit(sc.transform(cframe(Xtr)))
    Ztr = pca.transform(sc.transform(cframe(Xtr)))
    sils = {k: silhouette_score(Ztr, KMeans(k, n_init=10, random_state=SEED).fit_predict(Ztr)) for k in range(3, 9)}
    K = max(sils, key=sils.get)
    km = KMeans(K, n_init=20, random_state=SEED).fit(Ztr)

    Xall = pd.concat([Xtr, Xte]); yall = pd.concat([ytr, yte])
    Sall = sc.transform(cframe(Xall)); Zall = pca.transform(Sall)
    seg = np.concatenate([km.labels_, km.predict(pca.transform(sc.transform(cframe(Xte))))])
    oof_best = cross_val_predict(Pipeline([("prep", prep()), ("model", cands[best_name])]), Xtr, ytr, cv=kf)
    S = pd.DataFrame({"split": ["train"] * len(Xtr) + ["test"] * len(Xte), "segment": seg, "y_log": yall.values,
                      "pred_log": np.concatenate([oof_best, pred_te])}, index=Xall.index)
    S["price"], S["pred_price"] = np.expm1(S.y_log), np.expm1(S.pred_log)
    S["resid"] = S.y_log - S.pred_log
    S["Sale Condition"] = meta.loc[S.index, "Sale Condition"]; S["nonstandard"] = S["Sale Condition"] != "Normal"
    g_med, g_sc = mad_stats(S.resid.values)
    seg_stats = {s: (mad_stats(g.resid.values) if len(g) >= 30 else (g_med, g_sc)) for s, g in S.groupby("segment")}
    S["z_global"] = (S.resid - g_med) / g_sc
    S["z_segment"] = [(r - seg_stats[s][0]) / seg_stats[s][1] for r, s in zip(S.resid, S.segment)]

    # segment labels (price only used afterwards, to describe)
    prof = Xall.assign(segment=seg, price=S.price.values).groupby("segment").agg(
        houses=("Total SF", "size"), avg_total_sf=("Total SF", "mean"), avg_quality=("Overall Qual", "mean"), avg_age=("House Age", "mean"),
        median_lot=("Lot Area", "median"), avg_baths=("Total Bath", "mean"), median_price=("price", "median"))
    def lab(r):
        z = lambda v, c: (v - Xtr[c].mean()) / Xtr[c].std()
        s_, a_, q_ = z(r.avg_total_sf, "Total SF"), z(r.avg_age, "House Age"), z(r.avg_quality, "Overall Qual")
        return f"{'Large' if s_ > .5 else 'Small' if s_ < -.5 else 'Mid-size'} {'newer' if a_ < -.5 else 'older' if a_ > .5 else 'mid-age'} {'high-quality' if q_ > .5 else 'low-quality' if q_ < -.5 else 'average-quality'}"
    seg_names = {s: f"S{s} · {lab(r)}" for s, r in prof.iterrows()}
    prof["label"] = prof.index.map(seg_names)
    S["segment_name"] = S.segment.map(seg_names)

    # Isolation Forest + LOF on features + log price + log price/sqft
    tsf = np.log1p(Xall["Total SF"].values); ref = (ytr.values - np.log1p(Xtr["Total SF"].values)).mean()
    def build_M(yl): return np.hstack([Sall, ((yl - ytr.mean()) / ytr.std()).reshape(-1, 1), (((yl - tsf) - ref) / .3).reshape(-1, 1)])
    M = build_M(S.y_log.values); is_tr = (S.split == "train").values
    rate = float(np.clip((S.z_global.abs() > 3).mean(), .01, .5))
    iso = IsolationForest(n_estimators=300, random_state=SEED).fit(M[is_tr])
    S["if_score"] = -iso.score_samples(M); thr = np.quantile(S.if_score[is_tr], 1 - rate); S["flag_if"] = S.if_score > thr
    lof = LocalOutlierFactor(n_neighbors=25, contamination=rate); S["flag_lof"] = lof.fit_predict(M) == -1; S["lof_score"] = -lof.negative_outlier_factor_
    S["neighbourhood"] = Xall["Neighborhood"]; S["total_sf"] = Xall["Total SF"]; S["quality"] = Xall["Overall Qual"]; S["age"] = Xall["House Age"]

    nn = {}
    for s in sorted(S.segment.unique()):
        idx = np.where(S.segment.values == s)[0]; nn[s] = (idx, NearestNeighbors(n_neighbors=min(8, len(idx))).fit(Sall[idx]))
    perm = permutation_importance(best, Xte, yte, n_repeats=3, random_state=SEED, scoring="neg_root_mean_squared_error", n_jobs=-1)
    imp = pd.Series(perm.importances_mean, index=Xte.columns).sort_values(ascending=False)
    p2 = PCA(2, random_state=SEED).fit_transform(Sall)
    S["pc1"], S["pc2"] = p2[:, 0], p2[:, 1]
    return dict(S=S, Xall=Xall, Xtr=Xtr, best=best, best_name=best_name, cv=cv_df, test=pd.DataFrame(test_m).T, K=K, sil=sils[K], sils=sils,
                prof=prof, seg_names=seg_names, seg_stats=seg_stats, g=(g_med, g_sc), nn=nn, Sall=Sall, imp=imp, source=source,
                cframe=cframe, sc=sc, pca=pca, km=km, rate=rate, yte=yte, pred_te=pred_te)

# ----------------------------------------------------------------- run
hero = st.empty()
hero.markdown('<div class="hero"><h1>🏠 Ames Price Anomaly Radar</h1><p>Is a high price suspicious, or just a big, new, high-quality house? Compare every sale with comparable homes.</p></div>', unsafe_allow_html=True)
with st.spinner("Training models, building market segments and scoring 2,900+ sales (first load only, about a minute)..."):
    try:
        B = build()
    except Exception as e:
        st.error(f"Could not load the dataset: {e}"); st.info("Place AmesHousing.txt next to app.py (download: https://jse.amstat.org/v19n3/decock/AmesHousing.txt)."); st.stop()
S, Xall, seg_names, K = B["S"].copy(), B["Xall"], B["seg_names"], B["K"]

# ----------------------------------------------------------------- sidebar filters
st.sidebar.markdown("## 🎛️ Control Panel")
thr = st.sidebar.slider("Flag threshold |z|", 1.5, 5.0, 3.0, .1, help="A sale is flagged when its robust z-score exceeds this value.")
S["flag_global"], S["flag_segment"] = S.z_global.abs() > thr, S.z_segment.abs() > thr
S["flag_type"] = np.select([S.flag_global & S.flag_segment, S.flag_global, S.flag_segment, S.flag_if],
                           ["Both residual flags", "Global only", "Segment only", "Isolation Forest only"], "Not flagged")
S["direction"] = np.where(S.resid > 0, "Above expected", "Below expected")
S["gap_pct"] = (np.exp(S.resid) - 1) * 100

st.sidebar.markdown("### Filters")
nbs = st.sidebar.multiselect("Neighbourhood", sorted(S.neighbourhood.unique()))
segs = st.sidebar.multiselect("Market segment", [seg_names[s] for s in sorted(seg_names)])
pmin, pmax = int(S.price.min()), int(S.price.max())
prange = st.sidebar.slider("Sale price ($)", pmin, pmax, (pmin, pmax), step=5000)
conds = st.sidebar.multiselect("Sale condition", sorted(S["Sale Condition"].unique()))
ftype = st.sidebar.multiselect("Flag status", list(COLORS), default=[])
dirn = st.sidebar.radio("Direction", ["Both", "Above expected", "Below expected"], horizontal=True)

F = S[(S.price >= prange[0]) & (S.price <= prange[1])]
if nbs: F = F[F.neighbourhood.isin(nbs)]
if segs: F = F[F.segment_name.isin(segs)]
if conds: F = F[F["Sale Condition"].isin(conds)]
if ftype: F = F[F.flag_type.isin(ftype)]
if dirn != "Both": F = F[F.direction == dirn]
st.sidebar.success(f"{len(F):,} of {len(S):,} sales match")
st.sidebar.markdown('<div class="disclaimer">A flag marks a sale for <b>review</b>. It is not a buy / sell recommendation.</div>', unsafe_allow_html=True)
st.sidebar.caption(f"Data source: {B['source']}")

tabs = st.tabs(["📊 Overview", "🔎 Anomaly Explorer", "🧾 Sale Inspector", "🧩 Market Segments", "🧮 Price Checker", "🧠 Model & Methods"])

# ================================================================= OVERVIEW
with tabs[0]:
    c = st.columns(6)
    tm = B["test"].iloc[1]
    kpi(c[0], "Sales analysed", f"{len(S):,}", "Ames, Iowa 2006-2010")
    kpi(c[1], "Global flags", f"{int(S.flag_global.sum())}", f"{S.flag_global.mean()*100:.1f}% of sales")
    kpi(c[2], "Segment flags", f"{int(S.flag_segment.sum())}", f"{S.flag_segment.mean()*100:.1f}% of sales")
    kpi(c[3], "Test MAE", f"${tm['MAE ($)']:,.0f}", B["best_name"])
    kpi(c[4], "Test R²", f"{tm['R2 (log)']:.3f}", "on ln(price)")
    kpi(c[5], "Segments", f"{K}", f"silhouette {B['sil']:.2f}")
    st.write("")
    a, b = st.columns([1.35, 1])
    with a:
        fig = px.scatter(F, x="pred_price", y="price", color="flag_type", color_discrete_map=COLORS, log_x=True, log_y=True, opacity=.8,
                         hover_data={"neighbourhood": True, "total_sf": ":.0f", "segment_name": True, "z_global": ":.2f", "z_segment": ":.2f", "pred_price": ":,.0f", "price": ":,.0f"},
                         title="Actual vs expected price (hover for details)")
        lo, hi = S.pred_price.min(), S.pred_price.max(); fig.add_shape(type="line", x0=lo, y0=lo, x1=hi, y1=hi, line=dict(dash="dash", color="#9AA6D1"))
        show(fig, 520)
    with b:
        cnt = pd.DataFrame({"Method": ["Global residual", "Segment residual", "Isolation Forest", "Local Outlier Factor"],
                            "Flagged": [S.flag_global.sum(), S.flag_segment.sum(), S.flag_if.sum(), S.flag_lof.sum()]})
        show(px.bar(cnt, x="Flagged", y="Method", orientation="h", color="Method", text="Flagged", title="Flags per detection method",
                    color_discrete_sequence=["#FFB800", "#5B8CFF", "#00C9A7", "#C86BFA"]).update_layout(showlegend=False), 250)
        rate = S.assign(f=S.flag_global | S.flag_segment).groupby("neighbourhood")["f"].mean().mul(100).sort_values(ascending=False).head(8).reset_index()
        show(px.bar(rate, x="f", y="neighbourhood", orientation="h", title="Highest flag rate by neighbourhood (%)", color="f",
                    color_continuous_scale="Sunset").update_layout(coloraxis_showscale=False, yaxis=dict(autorange="reversed")), 255)
    a, b = st.columns(2)
    with a:
        show(px.histogram(S, x="resid", nbins=70, color_discrete_sequence=["#8E54E9"], title="Residual distribution (ln scale ≈ % error)"), 330)
    with b:
        t = S.groupby("Sale Condition").agg(sales=("price", "size"), flagged=("flag_global", "mean")).reset_index(); t["flagged"] *= 100
        show(px.bar(t, x="Sale Condition", y="flagged", text=t["flagged"].round(1), color="flagged", color_continuous_scale="Tealgrn",
                    title="Global flag rate by sale condition (%) - external sanity check").update_layout(coloraxis_showscale=False), 330)

# ================================================================= EXPLORER
with tabs[1]:
    st.subheader("Global vs segment view of every sale")
    st.caption("Right of centre = overpriced relative to the whole market, above centre = overpriced relative to similar homes. Dashed lines = threshold.")
    a, b = st.columns([1.2, 1])
    with a:
        fig = px.scatter(F, x="z_global", y="z_segment", color="flag_type", color_discrete_map=COLORS, opacity=.8,
                         hover_data=["neighbourhood", "price", "pred_price", "segment_name"], title="Global z-score vs segment z-score")
        for v in (thr, -thr): fig.add_vline(x=v, line_dash="dash", line_color="#9AA6D1"); fig.add_hline(y=v, line_dash="dash", line_color="#9AA6D1")
        show(fig, 500)
    with b:
        show(px.box(F, x="segment_name", y="gap_pct", color="segment_name", title="Price gap vs expected (%) by segment").update_layout(showlegend=False, xaxis_title=""), 500)
    st.markdown("#### Flagged sales")
    FL = F[F.flag_type != "Not flagged"].assign(score=lambda t: t.z_global.abs() + t.z_segment.abs()).sort_values("score", ascending=False)
    cols = ["neighbourhood", "segment_name", "total_sf", "quality", "age", "price", "pred_price", "gap_pct", "z_global", "z_segment", "direction", "flag_type", "Sale Condition"]
    show_df = FL[cols].rename(columns={"neighbourhood": "Neighbourhood", "segment_name": "Segment", "total_sf": "Total SF", "quality": "Qual", "age": "Age",
                                       "price": "Actual $", "pred_price": "Expected $", "gap_pct": "Gap %", "z_global": "z global", "z_segment": "z segment",
                                       "direction": "Direction", "flag_type": "Flag"})
    table(show_df.round({"Expected $": 0, "Gap %": 1, "z global": 2, "z segment": 2, "Total SF": 0}), 380)
    st.download_button("⬇️ Download flagged sales (CSV)", show_df.to_csv().encode(), "flagged_sales.csv", "text/csv")

# ================================================================= INSPECTOR
def comparables(sid, n=5):
    pos = S.index.get_loc(sid); s = S.segment.iloc[pos]; idx, nn = B["nn"][s]
    _, nb = nn.kneighbors(B["Sall"][pos:pos + 1], n_neighbors=min(n + 1, len(idx)))
    ids = [i for i in S.index[idx[nb[0]]] if i != sid][:n]
    out = Xall.loc[ids, ["Neighborhood", "Total SF", "Overall Qual", "House Age", "Lot Area"]].copy()
    out["Sale price"] = S.loc[ids, "price"]; out["Sale condition"] = S.loc[ids, "Sale Condition"]; return out

with tabs[2]:
    st.subheader("Why was this sale flagged?")
    pool = (F if len(F) else S).assign(score=lambda t: t.z_global.abs() + t.z_segment.abs()).sort_values("score", ascending=False)
    ids = pool.index[:300].tolist()
    c1, c2 = st.columns([1, 3])
    pick = c1.selectbox("Sale # (most unusual first)", ids, format_func=lambda i: f"#{i} · {S.loc[i,'neighbourhood']} · ${S.loc[i,'price']:,.0f}")
    manual = c1.number_input("…or type a sale #", min_value=int(S.index.min()), max_value=int(S.index.max()), value=int(pick), step=1)
    sid = int(manual) if int(manual) in S.index else pick
    r, x = S.loc[sid], Xall.loc[sid]
    pills = {"Both residual flags": "red", "Global only": "amber", "Segment only": "blue", "Isolation Forest only": "green", "Not flagged": "green"}
    pill = f'<span class="pill {pills[r.flag_type]}">{r.flag_type}</span><span class="pill blue">{r.direction}</span>' + \
           ('' if r["Sale Condition"] == "Normal" else f'<span class="pill amber">Sale: {r["Sale Condition"]}</span>')
    st.markdown(f'<div class="card"><h3 style="margin:0">Sale #{sid} · {r.neighbourhood}</h3><div style="margin:8px 0">{pill}</div>'
                f'<span style="color:#9AA6D1">{seg_names[r.segment]} · {x["Total SF"]:.0f} sq ft · quality {x["Overall Qual"]:.0f}/10 · {x["House Age"]:.0f} years old</span></div>', unsafe_allow_html=True)
    m = st.columns(4)
    kpi(m[0], "Actual price", f"${r.price:,.0f}"); kpi(m[1], "Model-expected", f"${r.pred_price:,.0f}", f"{r.gap_pct:+.0f}% vs expected")
    kpi(m[2], "z (whole market)", f"{r.z_global:+.2f}", "threshold ±%.1f" % thr); kpi(m[3], "z (similar homes)", f"{r.z_segment:+.2f}", "threshold ±%.1f" % thr)
    st.write("")
    a, b = st.columns([1, 1.3])
    with a:
        g = go.Figure(go.Indicator(mode="gauge+number", value=float(np.clip(r.z_segment, -6, 6)), title={"text": "Segment z-score"},
                                   gauge=dict(axis=dict(range=[-6, 6]), bar=dict(color="#FFFFFF"),
                                              steps=[dict(range=[-6, -thr], color="#5B8CFF"), dict(range=[-thr, thr], color="#1F7A5C"), dict(range=[thr, 6], color="#FF4B5C")])))
        show(g, 300)
        iso_txt = "yes" if r.flag_if else "no"; lof_txt = "yes" if r.flag_lof else "no"
        st.markdown(f"**Isolation Forest flag:** {iso_txt} &nbsp;|&nbsp; **LOF flag:** {lof_txt}")
    with b:
        comp = comparables(sid)
        bar = pd.DataFrame({"Sale": [f"#{sid} (this sale)"] + [f"#{i}" for i in comp.index] + ["Model expected"],
                            "Price": [r.price] + comp["Sale price"].tolist() + [r.pred_price],
                            "Type": ["This sale"] + ["Comparable"] * len(comp) + ["Model"]})
        show(px.bar(bar, x="Sale", y="Price", color="Type", color_discrete_map={"This sale": "#FF4B5C", "Comparable": "#5B8CFF", "Model": "#00C9A7"},
                    title="This sale vs its closest comparables (same segment)"), 330)
    st.markdown("**Closest comparable sales**")
    table(comp.round(0), 230)
    st.caption(f"Median comparable price: ${comp['Sale price'].median():,.0f}")
    st.markdown('<div class="disclaimer">A flag identifies a sale for review. It is not a buy or sell recommendation. Unusual prices can come from data errors, negotiated or family sales, views or renovation quality.</div>', unsafe_allow_html=True)

# ================================================================= SEGMENTS
with tabs[3]:
    st.subheader("Market segments (built from property features only, never from price)")
    P = B["prof"].copy()
    c = st.columns(min(K, 6))
    for i, (s, row) in enumerate(P.iterrows()):
        kpi(c[i % len(c)], f"Segment {s}", f"{int(row.houses):,}", row.label.split(" · ")[1])
    a, b = st.columns(2)
    with a:
        norm = P[["avg_total_sf", "avg_quality", "avg_age", "median_lot", "avg_baths"]]; norm = (norm - norm.min()) / (norm.max() - norm.min() + 1e-9)
        names = ["Size", "Quality", "Age", "Lot", "Baths"]; fig = go.Figure()
        for s, row in norm.iterrows():
            fig.add_trace(go.Scatterpolar(r=list(row) + [row.iloc[0]], theta=names + [names[0]], fill="toself", name=f"S{s}", opacity=.6))
        fig.update_layout(title="Segment fingerprint (scaled 0-1)", polar=dict(bgcolor="rgba(0,0,0,0)")); show(fig, 450)
    with b:
        show(px.scatter(S, x="pc1", y="pc2", color="segment_name", opacity=.7, title="Segments in 2-D PCA space"), 450)
    show(px.box(S, x="segment_name", y="price", color="segment_name", title="Sale price by segment").update_layout(showlegend=False, xaxis_title=""), 380)
    table(P.drop(columns="label").round(1).rename(columns={"houses": "Houses", "avg_total_sf": "Avg Total SF", "avg_quality": "Avg Quality", "avg_age": "Avg Age",
                                                            "median_lot": "Median Lot", "avg_baths": "Avg Baths", "median_price": "Median Price $"}))
    ss = pd.DataFrame({"Segment": [seg_names[s] for s in B["seg_stats"]], "Residual spread (MAD scale)": [v[1] for v in B["seg_stats"].values()]})
    fig = px.bar(ss, x="Residual spread (MAD scale)", y="Segment", orientation="h", title="Typical model error differs by segment (why one global scale is unfair)", color_discrete_sequence=["#FFB800"])
    fig.add_vline(x=B["g"][1], line_dash="dash", annotation_text="global"); show(fig, 330)

# ================================================================= PRICE CHECKER
with tabs[4]:
    st.subheader("🧮 What-if Price Checker")
    st.caption("Describe a property and (optionally) an asking price. We estimate the expected price, assign it to a segment and check whether the asking price is typical for similar homes.")
    Xtr = B["Xtr"]
    c = st.columns(4)
    nb_in = c[0].selectbox("Neighbourhood", sorted(Xtr["Neighborhood"].unique()))
    gl = c[1].number_input("Above-ground living area (sq ft)", 400, 6000, 1500, 50)
    bs = c[2].number_input("Basement area (sq ft)", 0, 3000, 800, 50)
    qual_in = c[3].slider("Overall quality (1-10)", 1, 10, 6)
    c = st.columns(5)
    age_in = c[0].number_input("Age (years)", 0, 150, 20)
    lot_in = c[1].number_input("Lot area (sq ft)", 1000, 60000, 9000, 500)
    bed_in = c[2].number_input("Bedrooms", 0, 8, 3)
    bath_in = c[3].number_input("Bathrooms (total)", 0.5, 6.0, 2.0, 0.5)
    gar_in = c[4].number_input("Garage cars", 0, 4, 2)
    ask = st.number_input("Asking / sale price ($), optional (0 = skip)", 0, 2_000_000, 0, 5000)
    if st.button("Check this property", type="primary"):
        row = Xtr.median(numeric_only=True).to_frame().T
        for col in Xtr.columns:
            if col not in row: row[col] = Xtr[col].mode().iloc[0]
        row = row[Xtr.columns]
        for k, v in {"Neighborhood": nb_in, "Gr Liv Area": gl, "Total Bsmt SF": bs, "1st Flr SF": max(bs, gl * .6), "2nd Flr SF": max(gl - max(bs, gl * .6), 0),
                     "Total SF": gl + bs, "Overall Qual": qual_in, "House Age": age_in, "Year Built": 2008 - age_in, "Lot Area": lot_in, "Bedroom AbvGr": bed_in,
                     "TotRms AbvGrd": bed_in + 3, "Total Bath": bath_in, "Full Bath": int(bath_in), "Garage Cars": gar_in, "Garage Area": gar_in * 250,
                     "Has Garage": int(gar_in > 0), "Has Basement": int(bs > 0), "Has 2nd Floor": int(gl > max(bs, gl * .6))}.items():
            row[k] = v
        row = row.astype({c: Xtr[c].dtype for c in Xtr.columns if Xtr[c].dtype == object}, errors="ignore")
        pred = float(B["best"].predict(row)[0]); sg = int(B["km"].predict(B["pca"].transform(B["sc"].transform(B["cframe"](row))))[0])
        med, sc_ = B["seg_stats"][sg]
        lo, hi = np.expm1(pred + med - 1.96 * sc_), np.expm1(pred + med + 1.96 * sc_)
        m = st.columns(3)
        kpi(m[0], "Expected price", f"${np.expm1(pred):,.0f}"); kpi(m[1], "Typical range (95%)", f"${lo:,.0f} - ${hi:,.0f}", "for similar homes"); kpi(m[2], "Segment", f"S{sg}", seg_names[sg].split(" · ")[1])
        if ask > 0:
            z = (np.log1p(ask) - pred - med) / sc_
            verdict = ("🔴 Well above typical for similar homes: review" if z > thr else "🔵 Well below typical for similar homes: review" if z < -thr else "🟢 Within the typical range for similar homes")
            st.markdown(f'<div class="card"><h3 style="margin:0">{verdict}</h3><span style="color:#9AA6D1">Segment z-score {z:+.2f} (threshold ±{thr:.1f}) · asking ${ask:,.0f} is {(ask/np.expm1(pred)-1)*100:+.0f}% vs expected</span></div>', unsafe_allow_html=True)
        fig = go.Figure(); fig.add_trace(go.Box(y=S.loc[S.segment == sg, "price"], name=seg_names[sg], marker_color="#8E54E9", boxpoints=False))
        fig.add_hline(y=np.expm1(pred), line_color="#00C9A7", annotation_text="expected"); 
        if ask > 0: fig.add_hline(y=ask, line_color="#FF4B5C", annotation_text="asking")
        fig.update_layout(title="Where this property sits within its segment's prices"); show(fig, 380)
        st.markdown('<div class="disclaimer">Educational estimate from a 2006-2010 Ames, Iowa model. Not valuation or investment advice.</div>', unsafe_allow_html=True)

# ================================================================= MODEL & METHODS
with tabs[5]:
    st.subheader("Model performance and method comparison")
    a, b = st.columns(2)
    with a:
        st.markdown("**Cross-validated (5-fold, training set)**"); table(B["cv"].round(4))
        st.markdown("**Held-out test set**"); table(B["test"].round(4))
        base, fin = B["test"].iloc[0]["MAE ($)"], B["test"].iloc[1]["MAE ($)"]
        st.success(f"{B['best_name']} cuts test MAE by {(1 - fin / base) * 100:.0f}% versus the neighbourhood-median baseline.")
    with b:
        yt, yp = np.expm1(B["yte"]), np.expm1(B["pred_te"])
        fig = px.scatter(x=yt, y=yp, labels={"x": "Actual", "y": "Predicted"}, title="Test set: actual vs predicted", opacity=.7, color_discrete_sequence=["#00C9A7"])
        fig.add_shape(type="line", x0=yt.min(), y0=yt.min(), x1=yt.max(), y1=yt.max(), line=dict(dash="dash", color="#FF4B5C")); show(fig, 360)
    a, b = st.columns(2)
    with a:
        imp = B["imp"].head(12).iloc[::-1]
        show(px.bar(x=imp.values, y=imp.index, orientation="h", title="Top drivers of price (permutation importance)", labels={"x": "RMSE increase if shuffled", "y": ""}, color=imp.values, color_continuous_scale="Viridis").update_layout(coloraxis_showscale=False), 420)
    with b:
        fl = {"Global residual": S.flag_global, "Segment residual": S.flag_segment, "Isolation Forest": S.flag_if, "LOF": S.flag_lof}
        J = pd.DataFrame([[(a_ & b_).sum() / max((a_ | b_).sum(), 1) for b_ in fl.values()] for a_ in fl.values()], index=fl, columns=fl)
        show(px.imshow(J, text_auto=".2f", color_continuous_scale="Purples", title="Jaccard overlap between flag sets", zmin=0, zmax=1), 420)
    st.markdown("#### How the system works")
    st.markdown("""
1. **Clean & engineer** features (age, total area, bathrooms, amenity flags); NA = "amenity absent", price never used as a predictor.
2. **Predict** ln(price) with regularised linear and gradient-boosted models inside leakage-safe pipelines.
3. **Segment** houses with K-Means on property features only (price excluded), chosen by silhouette score.
4. **Flag** sales three ways: global residual z-score, segment-relative z-score (median / MAD), and Isolation Forest (+ LOF).
5. **Explain** each flag with its closest comparable sales.

**Limitations:** one city, 2006-2010 only; no ground-truth anomaly labels; flags can reflect data errors, negotiated / non-arm's-length sales, views or renovations.
""")
