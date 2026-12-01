import os
import sys
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
import streamlit as st

import numpy.random._pickle as _np_pickle
import sklearn.compose._column_transformer as _ct_mod
import sklearn._loss._loss as _sk_loss

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge, Lasso
from sklearn.ensemble import GradientBoostingRegressor, StackingRegressor
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, mean_absolute_percentage_error

warnings.filterwarnings("ignore")

# ==============================================================================
# CẦU NỐI TƯƠNG THÍCH KHI NẠP FILE .PKL TỪ GOOGLE COLAB TRÊN MÁY LOCAL
# ==============================================================================
sys.modules.setdefault("numpy._core", np.core)
sys.modules.setdefault("numpy._core.multiarray", np.core.multiarray)
sys.modules.setdefault("numpy._core._multiarray_umath", np.core._multiarray_umath)
sys.modules.setdefault("_loss", _sk_loss)

_orig_bg_ctor = _np_pickle.__bit_generator_ctor
def _patched_bg_ctor(bit_generator_name="MT19937"):
    if isinstance(bit_generator_name, type):
        bit_generator_name = bit_generator_name.__name__
    return _orig_bg_ctor(bit_generator_name)

_np_pickle.__bit_generator_ctor = _patched_bg_ctor

if not hasattr(_ct_mod, "_RemainderColsList"):
    class _RemainderColsList(list):
        pass
    _ct_mod._RemainderColsList = _RemainderColsList

# ==============================================================================
# CẤU HÌNH TRANG & GIAO DIỆN
# ==============================================================================
st.set_page_config(
    page_title="Định giá Bất động sản Đô thị | CO3029",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main-header {
        font-size: 2rem;
        font-weight: 700;
        color: #1E3A8A;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1rem;
        color: #4B5563;
        margin-bottom: 1.5rem;
    }
    .ci-banner {
        background-color: #F0F9FF;
        border-left: 5px solid #0284C7;
        padding: 1rem 1.25rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# TỪ ĐIỂN ÁNH XẠ NHÃN TIẾNG VIỆT CHO GIAO DIỆN THÂN THIỆN
# ==============================================================================
NEIGHBORHOOD_LABELS = {
    "Blmngtn": "Blmngtn (Bloomington Heights)",
    "Blueste": "Blueste (Bluestem)",
    "BrDale": "BrDale (Briardale)",
    "BrkSide": "BrkSide (Brookside)",
    "ClearCr": "ClearCr (Clear Creek)",
    "CollgCr": "CollgCr (College Creek)",
    "Crawfor": "Crawfor (Crawford)",
    "Edwards": "Edwards (Edwards)",
    "Gilbert": "Gilbert (Gilbert)",
    "Greens": "Greens (Greens)",
    "GrnHill": "GrnHill (Green Hills)",
    "IDOTRR": "IDOTRR (Iowa DOT and Rail Road)",
    "Landmrk": "Landmrk (Landmark)",
    "MeadowV": "MeadowV (Meadow Village)",
    "Mitchel": "Mitchel (Mitchell)",
    "NAmes": "NAmes (North Ames)",
    "NPkVill": "NPkVill (Northpark Villa)",
    "NWAmes": "NWAmes (Northwest Ames)",
    "NoRidge": "NoRidge (Northridge - Khu cao cấp)",
    "NridgHt": "NridgHt (Northridge Heights - Khu cao cấp)",
    "OldTown": "OldTown (Old Town)",
    "SWISU": "SWISU (South & West of Iowa State Univ)",
    "Sawyer": "Sawyer (Sawyer)",
    "SawyerW": "SawyerW (Sawyer West)",
    "Somerst": "Somerst (Somerset - Khu hiện đại)",
    "StoneBr": "StoneBr (Stone Brook - Khu biệt thự)",
    "Timber": "Timber (Timberland)",
    "Veenker": "Veenker (Veenker)"
}

QUAL_MAP = {
    "Ex": "Ex - Xuất sắc (Excellent)",
    "Gd": "Gd - Tốt (Good)",
    "TA": "TA - Trung bình / Khá (Typical/Average)",
    "Fa": "Fa - Yếu (Fair)",
    "Po": "Po - Kém (Poor)",
    "None": "None - Không có"
}

BLDG_MAP = {
    "1Fam": "1Fam - Nhà ở gia đình đơn lập",
    "TwnhsE": "TwnhsE - Nhà liền kề căn góc",
    "Twnhs": "Twnhs - Nhà liền kề căn giữa",
    "Duplex": "Duplex - Nhà song lập (2 hộ)",
    "2fmCon": "2fmCon - Nhà chuyển đổi 2 gia đình"
}

STYLE_MAP = {
    "1Story": "1Story - Nhà 1 tầng",
    "2Story": "2Story - Nhà 2 tầng",
    "1.5Fin": "1.5Fin - Nhà 1.5 tầng hoàn thiện",
    "SLvl": "SLvl - Nhà lệch tầng (Split Level)",
    "SFoyer": "SFoyer - Nhà tiền sảnh chia tầng"
}

# ==============================================================================
# HÀM TỰ ĐỘNG ĐỒNG BỘ MÔ HÌNH TỪ DỮ LIỆU NẾU .PKL LỆCH PHIÊN BẢN PYTHON
# ==============================================================================
def _preprocess_raw_ames(df):
    df = df[df["Gr Liv Area"] <= 4000].drop(columns=["Order", "PID"], errors="ignore").copy()
    none_cols = [
        "Pool QC", "Misc Feature", "Alley", "Fence", "Fireplace Qu",
        "Garage Type", "Garage Finish", "Garage Qual", "Garage Cond",
        "Bsmt Qual", "Bsmt Cond", "Bsmt Exposure", "BsmtFin Type 1", "BsmtFin Type 2",
        "Mas Vnr Type"
    ]
    for col in none_cols:
        if col in df.columns:
            df[col] = df[col].fillna("None")
    zero_cols = [
        "Garage Yr Blt", "Garage Area", "Garage Cars",
        "BsmtFin SF 1", "BsmtFin SF 2", "Bsmt Unf SF", "Total Bsmt SF",
        "Bsmt Full Bath", "Bsmt Half Bath", "Mas Vnr Area"
    ]
    for col in zero_cols:
        if col in df.columns:
            df[col] = df[col].fillna(0)
    df["Lot Frontage"] = df.groupby("Neighborhood")["Lot Frontage"].transform(
        lambda x: x.fillna(x.median())
    )
    for col in df.columns:
        if df[col].isnull().sum() > 0:
            if df[col].dtype == "object":
                df[col] = df[col].fillna(df[col].mode()[0])
            else:
                df[col] = df[col].fillna(df[col].median())

    df["TotalSF"] = df["Total Bsmt SF"] + df["1st Flr SF"] + df["2nd Flr SF"]
    df["TotalBath"] = (
        df["Full Bath"] + 0.5 * df["Half Bath"] +
        df["Bsmt Full Bath"] + 0.5 * df["Bsmt Half Bath"]
    )
    df["HouseAge"] = (df["Yr Sold"] - df["Year Built"]).clip(lower=0)
    df["RemodAge"] = (df["Yr Sold"] - df["Year Remod/Add"]).clip(lower=0)
    df["TotalPorchSF"] = (
        df["Wood Deck SF"] + df["Open Porch SF"] +
        df["Enclosed Porch"] + df["3Ssn Porch"] + df["Screen Porch"]
    )
    df["Qual_x_Area"] = df["Overall Qual"] * df["TotalSF"]
    df["HasPool"] = (df["Pool Area"] > 0).astype(int)
    df["HasGarage"] = (df["Garage Area"] > 0).astype(int)
    df["MS SubClass"] = df["MS SubClass"].astype(str)
    return df


def build_local_compatible_artifact():
    """Tự động huấn luyện lại & lưu artifact chuẩn phiên bản máy hiện tại từ AmesHousing.csv."""
    csv_candidates = [
        "data/raw/AmesHousing.csv",
        "../data/raw/AmesHousing.csv",
        "AmesHousing.csv",
        "notebooks/processed/ames_cleaned.csv"
    ]
    csv_path = next((p for p in csv_candidates if os.path.exists(p)), None)
    if csv_path is None:
        return None, None

    df = pd.read_csv(csv_path)
    if "TotalSF" not in df.columns:
        df = _preprocess_raw_ames(df)
    else:
        df["MS SubClass"] = df["MS SubClass"].astype(str)

    X = df.drop(columns=["SalePrice"])
    y = np.log1p(df["SalePrice"])
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    num_features = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_features = X.select_dtypes(include=["object"]).columns.tolist()

    preprocessor = ColumnTransformer(transformers=[
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler())
        ]), num_features),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
        ]), cat_features)
    ])

    final_stacking = StackingRegressor(
        estimators=[
            ("ridge", Ridge(alpha=15.0, random_state=42)),
            ("lasso", Lasso(alpha=0.0005, max_iter=10000, random_state=42)),
            ("gbr", GradientBoostingRegressor(n_estimators=300, learning_rate=0.05, max_depth=3, subsample=0.8, random_state=42)),
            ("lgbm", LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31, random_state=42, verbose=-1))
        ],
        final_estimator=Ridge(alpha=10.0),
        cv=5,
        n_jobs=-1
    )

    final_pipeline = Pipeline([("preprocessor", preprocessor), ("model", final_stacking)])
    final_pipeline.fit(X_train, y_train)

    y_pred_log = final_pipeline.predict(X_test)
    y_test_usd = np.expm1(y_test)
    y_pred_usd = np.expm1(y_pred_log)

    final_rmse = float(np.sqrt(mean_squared_error(y_test_usd, y_pred_usd)))
    final_mae = float(mean_absolute_error(y_test_usd, y_pred_usd))
    final_r2 = float(r2_score(y_test_usd, y_pred_usd))
    final_mape = float(mean_absolute_percentage_error(y_test_usd, y_pred_usd) * 100)
    residual_std_log = float(np.std(y_test - y_pred_log, ddof=1))

    lgbm_explain_pipe = Pipeline([
        ("preprocessor", preprocessor),
        ("model", LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31, random_state=42, verbose=-1))
    ])
    lgbm_explain_pipe.fit(X_train, y_train)

    default_record = {}
    for col in X_train.columns:
        if X_train[col].dtype == "object":
            default_record[col] = X_train[col].mode()[0]
        else:
            default_record[col] = float(X_train[col].median())

    artifact = {
        "pipeline": final_pipeline,
        "explainer_pipeline": lgbm_explain_pipe,
        "residual_std_log": residual_std_log,
        "feature_columns": X_train.columns.tolist(),
        "default_record": default_record,
        "neighborhoods": sorted(df["Neighborhood"].unique().tolist()),
        "metrics": {
            "RMSE": round(final_rmse, 2),
            "MAE": round(final_mae, 2),
            "R2": round(final_r2, 4),
            "MAPE": round(final_mape, 2)
        }
    }

    os.makedirs("models", exist_ok=True)
    save_path = "models/ames_housing_model.pkl"
    joblib.dump(artifact, save_path, compress=3)
    return artifact, f"{save_path} (Auto-synced from {csv_path})"


# ==============================================================================
# HÀM TẢI MÔ HÌNH ĐÃ ĐÓNG GÓI
# ==============================================================================
@st.cache_resource
def load_model_artifact(uploaded_file=None):
    if uploaded_file is not None:
        return joblib.load(uploaded_file), "Uploaded File"

    candidate_paths = [
        "models/ames_housing_model.pkl",
        "../models/ames_housing_model.pkl",
        "ames_housing_model.pkl"
    ]
    for path in candidate_paths:
        if os.path.exists(path):
            try:
                return joblib.load(path), path
            except Exception:
                # Nếu .pkl từ Colab khác phiên bản thư viện Cython với máy hiện tại -> tự động đồng bộ lại
                return build_local_compatible_artifact()

    return build_local_compatible_artifact()


def build_input_dataframe(artifact, user_inputs):
    """Tạo bản ghi đầy đủ các cột và tính lại các đặc trưng Feature Engineering."""
    record = artifact["default_record"].copy()
    record.update(user_inputs)

    record["Gr Liv Area"] = float(record["1st Flr SF"] + record["2nd Flr SF"])
    record["TotalSF"] = float(record["Total Bsmt SF"] + record["1st Flr SF"] + record["2nd Flr SF"])
    record["TotalBath"] = float(
        record["Full Bath"] + 0.5 * record["Half Bath"] +
        record["Bsmt Full Bath"] + 0.5 * record["Bsmt Half Bath"]
    )
    record["HouseAge"] = float(max(0, record["Yr Sold"] - record["Year Built"]))
    record["RemodAge"] = float(max(0, record["Yr Sold"] - record["Year Remod/Add"]))
    record["TotalPorchSF"] = float(
        record["Wood Deck SF"] + record["Open Porch SF"] +
        record["Enclosed Porch"] + record["3Ssn Porch"] + record["Screen Porch"]
    )
    record["Qual_x_Area"] = float(record["Overall Qual"] * record["TotalSF"])
    record["HasPool"] = int(record["Pool Area"] > 0)
    record["HasGarage"] = int(record["Garage Area"] > 0)
    record["MS SubClass"] = str(record["MS SubClass"])

    df_input = pd.DataFrame([record])
    df_input = df_input[artifact["feature_columns"]]
    return df_input


def render_local_shap_explanation(explainer_pipe, df_input):
    """Tính SHAP values cục bộ cho căn nhà vừa nhập và vẽ biểu đồ đóng góp."""
    preprocessor = explainer_pipe.named_steps["preprocessor"]
    lgbm_model = explainer_pipe.named_steps["model"]

    X_trans = preprocessor.transform(df_input)
    raw_names = preprocessor.get_feature_names_out()
    clean_names = [n.replace("num__", "").replace("cat__", "") for n in raw_names]
    X_trans_df = pd.DataFrame(X_trans, columns=clean_names)

    explainer = shap.TreeExplainer(lgbm_model)
    shap_exp = explainer(X_trans_df)

    vals = shap_exp.values[0]
    base_val = float(shap_exp.base_values[0])
    top_idx = np.argsort(np.abs(vals))[::-1][:10]

    top_features = [clean_names[i] for i in top_idx][::-1]
    top_shap_vals = [vals[i] for i in top_idx][::-1]

    pct_impacts = [(np.expm1(v)) * 100 for v in top_shap_vals]
    colors = ["#16A34A" if v >= 0 else "#DC2626" for v in top_shap_vals]

    fig, ax = plt.subplots(figsize=(9, 4.8))
    bars = ax.barh(top_features, pct_impacts, color=colors, edgecolor="none", height=0.62)
    ax.axvline(0, color="#374151", linewidth=1, linestyle="--")
    ax.set_xlabel("Mức độ tác động ước tính tới giá nhà (% so với mức cơ sở)")
    ax.set_title("Top 10 Yếu tố Ảnh hưởng Mạnh nhất đến Giá Dự báo (SHAP Local Explanation)", fontsize=12, fontweight="bold")
    ax.grid(axis="x", linestyle=":", alpha=0.6)

    for bar, pct in zip(bars, pct_impacts):
        x_pos = bar.get_width()
        offset = 0.4 if pct >= 0 else -0.4
        ha = "left" if pct >= 0 else "right"
        ax.text(x_pos + offset, bar.get_y() + bar.get_height() / 2, f"{pct:+.1f}%",
                va="center", ha=ha, fontsize=9, fontweight="bold", color="#1F2937")

    xlim = ax.get_xlim()
    margin = (xlim[1] - xlim[0]) * 0.16
    ax.set_xlim(xlim[0] - margin, xlim[1] + margin)
    plt.tight_layout()

    summary_df = pd.DataFrame({
        "Đặc trưng (Feature)": [clean_names[i] for i in top_idx],
        "SHAP Value (Log)": [round(float(vals[i]), 4) for i in top_idx],
        "Tác động ước tính (%)": [f"{(np.expm1(vals[i]))*100:+.2f}%" for i in top_idx],
        "Chiều hướng": ["Tăng giá ↑" if vals[i] >= 0 else "Giảm giá ↓" for i in top_idx]
    })
    return fig, summary_df, float(np.expm1(base_val))


# ==============================================================================
# GIAO DIỆN CHÍNH (MAIN UI)
# ==============================================================================
st.markdown('<div class="main-header">🏠 Hệ thống Định giá Bất động sản Đô thị (Hedonic Pricing)</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-header">Bài tập lớn Khai phá Dữ liệu (CO3029) — Mô hình Stacking Ensemble & Giải thích XAI (SHAP)</div>',
    unsafe_allow_html=True
)

with st.spinner("Đang nạp và kiểm tra tương thích mô hình..."):
    artifact, model_source = load_model_artifact()

if artifact is None:
    st.warning("⚠️ Chưa tìm thấy file mô hình `models/ames_housing_model.pkl` hoặc dữ liệu `data/raw/AmesHousing.csv`.")
    uploaded_pkl = st.file_uploader("Tải lên file ames_housing_model.pkl", type=["pkl"])
    if uploaded_pkl is not None:
        artifact, model_source = load_model_artifact(uploaded_pkl)
    else:
        st.stop()

with st.sidebar:
    st.header("ℹ️ Thông tin Mô hình")
    st.success(f"Đã nạp mô hình từ:\n`{model_source}`")
    metrics = artifact.get("metrics", {})
    col_s1, col_s2 = st.columns(2)
    col_s1.metric("Độ chính xác R²", f"{metrics.get('R2', 0):.4f}")
    col_s2.metric("Sai số MAPE", f"{metrics.get('MAPE', 0):.2f}%")
    col_s3, col_s4 = st.columns(2)
    col_s3.metric("Test RMSE", f"${metrics.get('RMSE', 0):,.0f}")
    col_s4.metric("Test MAE", f"${metrics.get('MAE', 0):,.0f}")

    st.divider()
    st.markdown("**Kiến trúc Mô hình:**")
    st.markdown(
        "- **Dự báo chính:** Stacking Ensemble (`Ridge` + `Lasso` + `Gradient Boosting` + `LightGBM`)\n"
        "- **Khoảng tin cậy 95%:** Ước lượng từ độ lệch chuẩn phần dư trên thang `Log1p`\n"
        "- **Giải thích XAI:** TreeSHAP trên `Tuned LightGBM`"
    )

tab_predict, tab_insights = st.tabs(["🔮 Định giá & Giải thích SHAP", "📊 Đánh giá Mô hình & Biểu đồ Báo cáo"])

with tab_predict:
    st.subheader("1. Nhập thông số bất động sản cần định giá")

    with st.form("valuation_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("##### 📍 Vị trí & Kiến trúc")
            neighborhoods = artifact.get("neighborhoods", list(NEIGHBORHOOD_LABELS.keys()))
            default_nb_idx = neighborhoods.index("CollgCr") if "CollgCr" in neighborhoods else 0
            neighborhood = st.selectbox(
                "Khu vực vị trí (Neighborhood)",
                options=neighborhoods,
                index=default_nb_idx,
                format_func=lambda x: NEIGHBORHOOD_LABELS.get(x, x)
            )
            bldg_type = st.selectbox(
                "Loại hình nhà ở (Bldg Type)",
                options=list(BLDG_MAP.keys()),
                format_func=lambda x: BLDG_MAP.get(x, x)
            )
            house_style = st.selectbox(
                "Kiểu kết cấu tầng (House Style)",
                options=list(STYLE_MAP.keys()),
                index=1,
                format_func=lambda x: STYLE_MAP.get(x, x)
            )
            lot_area = st.number_input("Diện tích khuôn viên đất - Lot Area (sqft)", min_value=1000, max_value=100000, value=9500, step=250)
            year_built = st.slider("Năm xây dựng (Year Built)", min_value=1900, max_value=2010, value=2004)
            year_remod = st.slider("Năm cải tạo gần nhất (Year Remod/Add)", min_value=1950, max_value=2010, value=2006)

        with col2:
            st.markdown("##### ⭐ Chất lượng & Nội thất")
            overall_qual = st.slider("Chất lượng tổng thể (Overall Qual: 1 - 10)", min_value=1, max_value=10, value=7)
            overall_cond = st.slider("Tình trạng bảo trì (Overall Cond: 1 - 10)", min_value=1, max_value=10, value=5)
            exter_qual = st.selectbox(
                "Chất lượng vật liệu ngoại thất (Exter Qual)",
                options=["Ex", "Gd", "TA", "Fa"],
                index=1,
                format_func=lambda x: QUAL_MAP.get(x, x)
            )
            kitchen_qual = st.selectbox(
                "Chất lượng nhà bếp (Kitchen Qual)",
                options=["Ex", "Gd", "TA", "Fa"],
                index=1,
                format_func=lambda x: QUAL_MAP.get(x, x)
            )
            bsmt_qual = st.selectbox(
                "Chất lượng tầng hầm (Bsmt Qual)",
                options=["Ex", "Gd", "TA", "Fa", "None"],
                index=1,
                format_func=lambda x: QUAL_MAP.get(x, x)
            )
            central_air = st.radio("Hệ thống điều hòa trung tâm (Central Air)", options=["Y", "N"], horizontal=True, index=0)

        with col3:
            st.markdown("##### 📐 Diện tích & Công năng")
            first_flr_sf = st.number_input("Diện tích sàn tầng 1 - 1st Flr SF (sqft)", min_value=300, max_value=4000, value=1050, step=50)
            second_flr_sf = st.number_input("Diện tích sàn tầng 2 - 2nd Flr SF (sqft)", min_value=0, max_value=3000, value=850, step=50)
            total_bsmt_sf = st.number_input("Diện tích tầng hầm - Total Bsmt SF (sqft)", min_value=0, max_value=4000, value=950, step=50)

            c_room1, c_room2 = st.columns(2)
            bedroom_abv = c_room1.number_input("Số phòng ngủ", min_value=0, max_value=8, value=3)
            full_bath = c_room2.number_input("Phòng tắm chính", min_value=0, max_value=4, value=2)

            c_gar1, c_gar2 = st.columns(2)
            garage_cars = c_gar1.selectbox("Sức chứa Gara (xe)", options=[0, 1, 2, 3, 4], index=2)
            garage_area = c_gar2.number_input("Diện tích Gara (sqft)", min_value=0, max_value=1500, value=500, step=25)

            c_ext1, c_ext2 = st.columns(2)
            fireplaces = c_ext1.selectbox("Số lò sưởi", options=[0, 1, 2, 3], index=1)
            wood_deck_sf = c_ext2.number_input("Sân gỗ Deck (sqft)", min_value=0, max_value=1000, value=120, step=20)

        submitted = st.form_submit_button("🚀 Định giá Bất động sản Ngay", use_container_width=True, type="primary")

    if submitted:
        valid_remod = max(year_built, year_remod)
        user_inputs = {
            "Neighborhood": neighborhood,
            "Bldg Type": bldg_type,
            "House Style": house_style,
            "Lot Area": float(lot_area),
            "Year Built": int(year_built),
            "Year Remod/Add": int(valid_remod),
            "Overall Qual": int(overall_qual),
            "Overall Cond": int(overall_cond),
            "Exter Qual": exter_qual,
            "Kitchen Qual": kitchen_qual,
            "Bsmt Qual": bsmt_qual,
            "Central Air": central_air,
            "1st Flr SF": float(first_flr_sf),
            "2nd Flr SF": float(second_flr_sf),
            "Total Bsmt SF": float(total_bsmt_sf),
            "Bedroom AbvGr": int(bedroom_abv),
            "Full Bath": int(full_bath),
            "Garage Cars": float(garage_cars),
            "Garage Area": float(garage_area),
            "Fireplaces": int(fireplaces),
            "Wood Deck SF": float(wood_deck_sf)
        }

        df_input = build_input_dataframe(artifact, user_inputs)

        pred_log = float(artifact["pipeline"].predict(df_input)[0])
        std_log = float(artifact["residual_std_log"])

        pred_price = np.expm1(pred_log)
        lower_95 = np.expm1(pred_log - 1.96 * std_log)
        upper_95 = np.expm1(pred_log + 1.96 * std_log)

        total_sf = float(df_input["TotalSF"].iloc[0])
        price_per_sqft = pred_price / total_sf if total_sf > 0 else 0

        st.divider()
        st.subheader("2. Kết quả Định giá & Khoảng tin cậy 95%")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("💰 Giá Dự báo Trung tâm", f"${pred_price:,.0f}")
        m2.metric("📉 Biên dưới (95% CI)", f"${lower_95:,.0f}", delta=f"-${pred_price - lower_95:,.0f}", delta_color="off")
        m3.metric("📈 Biên trên (95% CI)", f"${upper_95:,.0f}", delta=f"+${upper_95 - pred_price:,.0f}", delta_color="off")
        m4.metric("📏 Đơn giá / Tổng diện tích", f"${price_per_sqft:,.1f} / sqft", help=f"Tổng diện tích sử dụng TotalSF = {total_sf:,.0f} sqft")

        st.markdown(
            f"""
            <div class="ci-banner">
                <strong>📌 Nhận định định giá:</strong> Với tổng diện tích sử dụng <b>{total_sf:,.0f} sqft</b> tại khu vực
                <b>{NEIGHBORHOOD_LABELS.get(neighborhood, neighborhood)}</b> (Chất lượng <b>{overall_qual}/10</b>),
                giá trị chuyển nhượng hợp lý ước tính đạt <b>${pred_price:,.2f}</b>.<br>
                Với độ tin cậy <b>95%</b>, mức giá giao dịch thực tế trên thị trường nằm trong khoảng từ
                <b>${lower_95:,.2f}</b> đến <b>${upper_95:,.2f}</b>.
            </div>
            """,
            unsafe_allow_html=True
        )

        st.subheader("3. Giải thích Nguyên nhân Định giá (Explainable AI - SHAP)")
        if "explainer_pipeline" in artifact:
            with st.spinner("Đang phân tích đóng góp từng đặc trưng bằng SHAP..."):
                fig_shap, shap_table, base_market_price = render_local_shap_explanation(
                    artifact["explainer_pipeline"], df_input
                )
            col_chart, col_tbl = st.columns([1.35, 1])
            with col_chart:
                st.pyplot(fig_shap)
            with col_tbl:
                st.markdown(f"**Giá cơ sở trung bình thị trường (Base Value):** `${base_market_price:,.0f}`")
                st.dataframe(shap_table, use_container_width=True, hide_index=True)
        else:
            st.info("File mô hình chưa đính kèm `explainer_pipeline` để vẽ biểu đồ SHAP cục bộ.")

with tab_insights:
    st.subheader("Tổng quan Hiệu suất Mô hình & Quy trình Khai phá")
    st.markdown("""
    Hệ thống áp dụng quy trình chuẩn **CRISP-DM / KDD** trên tập dữ liệu **Ames Housing**:
    1. **Tiền xử lý & Lọc ngoại biên:** Biến đổi `Log1p` biến mục tiêu `SalePrice` để triệt tiêu độ lệch phải (`Skewness` giảm từ `1.74` xuống `-0.01`), loại bỏ ngoại biên diện tích cực đoan (`Gr Liv Area > 4000`), điền khuyết thiếu theo ngữ nghĩa bất động sản và tạo 8 đặc trưng mới (`TotalSF`, `Qual_x_Area`, `TotalBath`, `HouseAge`,...).
    2. **Mô hình hóa & Tối ưu hóa:** So sánh 6 thuật toán hồi quy qua **5-Fold Cross-Validation** (`Ridge`, `Lasso`, `ElasticNet`, `Gradient Boosting`, `LightGBM`) và kết hợp thành **Stacking Ensemble**.
    3. **Ước lượng bất định:** Sử dụng phân phối phần dư trên thang đo logarit để tính khoảng tin cậy dự báo **95% Prediction Interval**.
    """)

    figure_dirs = ["reports/figures", "figures", "../reports/figures", "../notebooks/figures"]
    fig_dir = next((d for d in figure_dirs if os.path.exists(d)), None)

    if fig_dir:
        st.divider()
        st.subheader("Biểu đồ Phân tích & Đánh giá từ Quá trình Huấn luyện")
        available_figs = [
            ("02_target_distribution.png", "Phân phối SalePrice trước và sau biến đổi Log1p"),
            ("06_model_comparison.png", "So sánh hiệu suất 6 thuật toán Hồi quy (RMSE & R²)"),
            ("07_actual_vs_predicted_residuals.png", "Giá Thực tế vs Giá Dự báo & Phân phối Phần dư 95% CI"),
            ("08_shap_summary.png", "SHAP Summary Plot - Tác động toàn cục của Top 15 đặc trưng")
        ]
        cols_fig = st.columns(2)
        shown = 0
        for fname, caption in available_figs:
            fpath = os.path.join(fig_dir, fname)
            if os.path.exists(fpath):
                cols_fig[shown % 2].image(fpath, caption=caption, use_container_width=True)
                shown += 1
