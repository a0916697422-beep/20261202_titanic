"""以隨機森林預測 Titanic 乘客生存機率的 Streamlit 應用程式。"""

from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


DATA_PATH = Path(__file__).with_name("titanic.csv")
FEATURE_COLUMNS = [
    "pclass",
    "sex",
    "age",
    "sibsp",
    "parch",
    "fare",
    "embarked",
]
CATEGORICAL_COLUMNS = ["sex", "embarked"]
NUMERIC_COLUMNS = [column for column in FEATURE_COLUMNS if column not in CATEGORICAL_COLUMNS]


@st.cache_resource
def train_model():
    """讀取已清理的 CSV，編碼類別欄位並訓練隨機森林模型。"""
    if not DATA_PATH.is_file():
        raise FileNotFoundError(
            f"找不到 {DATA_PATH.name}。請先執行 `python prepare_data.py` 產生資料檔。"
        )

    data = pd.read_csv(DATA_PATH)
    required_columns = FEATURE_COLUMNS + ["survived"]
    missing_columns = set(required_columns).difference(data.columns)
    if missing_columns:
        raise ValueError(f"CSV 缺少必要欄位：{', '.join(sorted(missing_columns))}")
    if data[required_columns].isna().any().any():
        raise ValueError("CSV 的模型欄位仍有空值，請重新執行 `python prepare_data.py`。")

    features = data[FEATURE_COLUMNS]
    target = data["survived"].astype(int)
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=42,
        stratify=target,
    )

    # 將類別欄位轉為 One-Hot 特徵；數值欄位直接交給隨機森林。
    preprocessor = ColumnTransformer(
        transformers=[
            ("categories", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLUMNS),
            ("numbers", "passthrough", NUMERIC_COLUMNS),
        ]
    )
    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=300,
                    random_state=42,
                    class_weight="balanced",
                ),
            ),
        ]
    )
    model.fit(x_train, y_train)
    accuracy = model.score(x_test, y_test)
    return model, accuracy


st.set_page_config(page_title="Titanic 生存預測", page_icon="🚢")
st.title("🚢 Titanic 生存預測")
st.write("輸入乘客資料，使用隨機森林模型預測其生存結果。")

try:
    model, test_accuracy = train_model()
except (FileNotFoundError, ValueError) as error:
    st.error(str(error))
    st.stop()

st.caption(f"模型測試資料準確率：{test_accuracy:.1%}（僅供教學示範）")

with st.form("passenger_form"):
    st.subheader("乘客資料")
    left, right = st.columns(2)
    with left:
        pclass = st.selectbox("船艙等級", [1, 2, 3], index=2)
        sex = st.selectbox(
            "性別",
            ["female", "male"],
            format_func=lambda value: "女性" if value == "female" else "男性",
        )
        age = st.number_input("年齡", min_value=0.0, max_value=100.0, value=30.0, step=1.0)
        sibsp = st.number_input("同行兄弟姊妹／配偶人數", min_value=0, max_value=10, value=0, step=1)
    with right:
        parch = st.number_input("同行父母／子女人數", min_value=0, max_value=10, value=0, step=1)
        fare = st.number_input("票價", min_value=0.0, max_value=600.0, value=32.0, step=1.0)
        embarked = st.selectbox(
            "登船港口",
            ["S", "C", "Q"],
            format_func=lambda value: {
                "S": "S — Southampton",
                "C": "C — Cherbourg",
                "Q": "Q — Queenstown",
            }[value],
        )

    submitted = st.form_submit_button("預測生存結果", type="primary")

if submitted:
    passenger = pd.DataFrame(
        [
            {
                "pclass": pclass,
                "sex": sex,
                "age": age,
                "sibsp": sibsp,
                "parch": parch,
                "fare": fare,
                "embarked": embarked,
            }
        ],
        columns=FEATURE_COLUMNS,
    )
    prediction = int(model.predict(passenger)[0])
    survival_probability = model.predict_proba(passenger)[0][1]

    if prediction == 1:
        st.success(f"預測結果：可能生還（生還機率 {survival_probability:.1%}）")
    else:
        st.warning(f"預測結果：可能未能生還（生還機率 {survival_probability:.1%}）")
