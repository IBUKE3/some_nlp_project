import html
import json
import re
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Avito Price Chat Viewer",
    page_icon="💬",
    layout="wide",
)

st.markdown(
    """
    <style>
      .chat-wrap {
        display: flex;
        flex-direction: column;
        gap: 10px;
        padding: 12px 4px;
      }
      .msg-row {
        display: flex;
        width: 100%;
      }
      .msg-row.buyer { justify-content: flex-start; }
      .msg-row.seller { justify-content: flex-end; }
      .bubble {
        max-width: 72%;
        padding: 10px 14px;
        border-radius: 14px;
        line-height: 1.45;
        font-size: 15px;
        box-shadow: 0 1px 2px rgba(0,0,0,0.06);
        white-space: pre-wrap;
        word-wrap: break-word;
      }
      .bubble.buyer {
        background: #f1f5f9;
        color: #0f172a;
        border-bottom-left-radius: 4px;
      }
      .bubble.seller {
        background: #dbeafe;
        color: #0f172a;
        border-bottom-right-radius: 4px;
      }
      .role-label {
        font-size: 11px;
        font-weight: 600;
        opacity: 0.65;
        margin-bottom: 4px;
        text-transform: uppercase;
        letter-spacing: 0.03em;
      }
      mark.price-target {
        background: #bbf7d0;
        color: #14532d;
        padding: 1px 4px;
        border-radius: 4px;
        font-weight: 700;
        border: 1px solid #4ade80;
      }
      mark.price-pred-wrong {
        background: #fecaca;
        color: #7f1d1d;
        padding: 1px 4px;
        border-radius: 4px;
        font-weight: 700;
        border: 1px solid #f87171;
      }
      mark.price-seller-warn {
        background: #fef08a;
        color: #713f12;
        padding: 1px 4px;
        border-radius: 4px;
        border: 1px dashed #eab308;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_csv(file) -> pd.DataFrame:
    return pd.read_csv(file, dtype={"chat_id": str}, encoding="utf-8")


def parse_payload(raw_payload: str) -> list[dict]:
    try:
        data = json.loads(raw_payload)
        return data if isinstance(data, list) else []
    except Exception:
        return []


def highlight_span(text: str, target: str | None, pred: str | None, is_buyer: bool) -> str:
    safe_text = html.escape(text)
    if not target or target == "NONE":
        target = None
    if not pred or pred == "NONE":
        pred = None

    # Подсвечиваем только если span реально присутствует в сообщении (с учётом регистра)
    def wrap_first(s: str, needle: str, css_class: str, title: str) -> str:
        esc_needle = html.escape(needle)
        pattern = re.escape(esc_needle)
        return re.sub(
            pattern,
            lambda m: f'<mark class="{css_class}" title="{title}">{m.group(0)}</mark>',
            s,
        )

    if is_buyer:
        if target and target in text:
            safe_text = wrap_first(safe_text, target, "price-target", "Эталон (target)")
        if pred and pred != target and pred in text:
            safe_text = wrap_first(safe_text, pred, "price-pred-wrong", "Ошибка (pred)")
    else:
        # Полезно подсветить, если таргет случайно встречается и у продавца (проверка качества разметки)
        if target and target in text:
            safe_text = wrap_first(safe_text, target, "price-seller-warn", "Совпадение в реплике продавца")

    return safe_text


st.title("💬 Просмотр датасета диалогов (Avito Price)")

with st.sidebar:
    st.header("1. Загрузка данных")
    main_file = st.file_uploader("CSV датасета (train / val / test)", type=["csv"])
    pred_file = st.file_uploader("CSV предсказаний (опционально, answer.csv)", type=["csv"])

if main_file is None:
    st.info("Загрузи `train.csv`, `val.csv` или `test.csv` в левой панели, чтобы начать просмотр.")
    st.stop()

df = load_csv(main_file)
has_target = "target" in df.columns
if has_target:
    df["target_clean"] = df["target"].fillna("NONE").astype(str)
else:
    df["target_clean"] = "NONE"

if pred_file is not None:
    df_pred = load_csv(pred_file)
    pred_col = "target_price" if "target_price" in df_pred.columns else df_pred.columns[1]
    df = df.merge(
        df_pred[["chat_id", pred_col]].rename(columns={pred_col: "pred_clean"}),
        on="chat_id",
        how="left",
    )
    df["pred_clean"] = df["pred_clean"].fillna("NONE").astype(str)
    has_pred = True
else:
    has_pred = False

with st.sidebar:
    st.header("2. Фильтры")
    verticals = sorted(df["vertical"].dropna().unique().tolist()) if "vertical" in df.columns else []
    sel_verticals = st.multiselect("Вертикаль", verticals, default=verticals)

    target_filter = "Все"
    if has_target:
        target_filter = st.radio(
            "Наличие target",
            ["Все", "Только с ценой", "Только NONE"],
            index=0,
        )

    pred_filter = "Все"
    if has_target and has_pred:
        pred_filter = st.radio(
            "Сравнение с pred",
            ["Все", "Только ошибки (pred != target)", "Верная цена (C)", "Ложная цена (FP)", "Пропуск цены (FN)"],
            index=0,
        )

    search_q = st.text_input("Поиск по тексту или chat_id", placeholder="например: 12,5к или 007")

filtered = df.copy()
if sel_verticals and "vertical" in filtered.columns:
    filtered = filtered[filtered["vertical"].isin(sel_verticals)]

if has_target:
    if target_filter == "Только с ценой":
        filtered = filtered[filtered["target_clean"] != "NONE"]
    elif target_filter == "Только NONE":
        filtered = filtered[filtered["target_clean"] == "NONE"]

if has_target and has_pred:
    if pred_filter == "Только ошибки (pred != target)":
        filtered = filtered[filtered["pred_clean"] != filtered["target_clean"]]
    elif pred_filter == "Верная цена (C)":
        filtered = filtered[(filtered["target_clean"] != "NONE") & (filtered["pred_clean"] == filtered["target_clean"])]
    elif pred_filter == "Ложная цена (FP)":
        filtered = filtered[(filtered["target_clean"] == "NONE") & (filtered["pred_clean"] != "NONE")]
    elif pred_filter == "Пропуск цены (FN)":
        filtered = filtered[(filtered["target_clean"] != "NONE") & (filtered["pred_clean"] == "NONE")]

if search_q.strip():
    q = search_q.strip().lower()
    mask = (
        filtered["chat_id"].astype(str).str.lower().str.contains(q, na=False)
        | filtered["payload"].astype(str).str.lower().str.contains(q, na=False)
        | filtered["target_clean"].astype(str).str.lower().str.contains(q, na=False)
    )
    filtered = filtered[mask]

st.caption(f"Показано диалогов: **{len(filtered)}** из {len(df)}")

if len(filtered) == 0:
    st.warning("По текущим фильтрам ничего не найдено.")
    st.stop()

col_nav1, col_nav2, col_nav3 = st.columns([1, 2, 1])
with col_nav2:
    idx = st.number_input(
        "Номер диалога (индекс в отфильтрованном списке)",
        min_value=0,
        max_value=len(filtered) - 1,
        value=0,
        step=1,
    )

row = filtered.iloc[int(idx)]
target_val = row["target_clean"] if has_target else None
pred_val = row["pred_clean"] if has_pred else None
messages = parse_payload(row["payload"])

# Верхняя карточка с метаданными
m1, m2, m3, m4 = st.columns(4)
m1.metric("chat_id", str(row["chat_id"]))
m2.metric("vertical", str(row.get("vertical", "—")))
m3.metric("target", target_val if has_target else "—")
if has_pred:
    match_icon = "✅" if pred_val == target_val else "❌"
    m4.metric(f"pred {match_icon}", pred_val)
else:
    m4.metric("Сообщений", len(messages))

# Проверка, нашёлся ли target как точная подстрока в репликах покупателя
if has_target and target_val != "NONE":
    in_buyer = any((not m.get("side", False)) and (target_val in str(m.get("text", ""))) for m in messages)
    if not in_buyer:
        st.warning(
            f"Эталон `{target_val}` не найден как точная подстрока ни в одной реплике покупателя (`side: false`)."
        )

st.divider()

# Отрисовка диалога
chat_html = ['<div class="chat-wrap">']
for m in messages:
    is_seller = bool(m.get("side", False))
    side_cls = "seller" if is_seller else "buyer"
    role_text = "Продавец (side: true)" if is_seller else "Покупатель (side: false)"
    raw_text = str(m.get("text", ""))
    rendered = highlight_span(raw_text, target_val, pred_val, is_buyer=not is_seller)
    chat_html.append(
        f'<div class="msg-row {side_cls}">'
        f'  <div class="bubble {side_cls}">'
        f'    <div class="role-label">{role_text}</div>'
        f'    <div>{rendered}</div>'
        f'  </div>'
        f'</div>'
    )
chat_html.append("</div>")

st.markdown("\n".join(chat_html), unsafe_allow_html=True)

with st.expander("Сырой JSON (`payload`)"):
    st.json(messages)
