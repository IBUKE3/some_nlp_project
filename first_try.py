import csv
import json
import re
from collections import defaultdict
from dataclasses import asdict, dataclass
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold

VERTICALS = ["Goods", "Transport", "Realty", "Services"]

DATE_TIME_RE = re.compile(
    r"(?:\b\d{1,2}[./-]\d{1,2}(?:[./-]\d{2,4})?\b"
    r"|\b\d{1,2}:\d{2}(?::\d{2})?\b"
    r"|\b\d{1,2}\s*(?:январ\w|феврал\w|март\w|апрел\w|ма[йя]|июн\w|июл\w|"
    r"август\w|сентябр\w|октябр\w|ноябр\w|декабр\w|числ\w)\b"
    r"|\bс\s+\d{1,2}\s+(?:до|по|-|–)\s+\d{1,2}\b"
    r"|(?:\+7|8)?\s*\(?\d{3}\)?[\s-]?\d{3}[\s-]?\d{2}[\s-]?\d{2})",
    re.IGNORECASE,
)

NOISE_CTX_RE = re.compile(
    r"(доставк\w*|сдэк|авито\s*доставк\w*|почт\w*|курьер\w*|обмен\w*|доплат\w*|"
    r"скид\w*|комисс\w*|рассрочк\w*|залог\w*|депозит\w*|пробег\w*|размер\w*|тел\w*)",
    re.IGNORECASE,
)

UNIT_RE = re.compile(
    r"(?:к|k|тыс\.?|тысяч\w*|т\.?р\.?|млн|лям\w*|руб\w*|₽|р\.?)",
    re.IGNORECASE,
)

SPAN_RE = re.compile(
    r"(?<!\w)\d+(?:[.,]\d+)?(?:\s+\d{3})*"
    r"(?:[кk]\d+|\s*(?:к|k|тыс\.?|тысяч\w*|т\.?р\.?|млн|лям\w*|руб\w*|₽|р\.?))?(?!\w)",
    re.IGNORECASE,
)

LEADING_TRIM_RE = re.compile(
    r"^(?:ну\s+|а\s+|и\s+)?(?:за|до|максимум|потолок|не\s+больше|около|где-то|примерно|от|по)\s+",
    re.IGNORECASE,
)
TRAILING_TRIM_RE = re.compile(r"[\s\?\.!,;:]+$")


@dataclass
class CandRow:
    chat_id: str
    vertical: str
    cand_idx: int
    msg_idx: int
    start: int
    end: int
    span: str
    value_est: float
    has_unit: int
    is_date_overlap: int
    has_noise_ctx: int
    rel_pos: float
    buyer_msgs_cnt: int
    seller_after: int
    ctx_text: str
    label_stage1: int = 0
    label_stage2: int = 0


def is_buyer_side(side) -> bool:
    if isinstance(side, bool):
        return not side
    if isinstance(side, (int, float)):
        return side == 0
    if isinstance(side, str):
        return side.strip().lower() in {"false", "0", "buyer"}
    return False


def estimate_value(span: str) -> tuple[float, int]:
    s = span.lower().replace("\xa0", " ")
    has_unit = 1 if UNIT_RE.search(s) else 0
    mult = 1.0
    if re.search(r"(?:млн|лям)", s):
        mult = 1_000_000.0
    elif re.search(r"(?:к\b|k\b|тыс|т\.?р)", s):
        mult = 1_000.0

    m_kmid = re.search(r"(\d+(?:[.,]\d+)?)[кk](\d+)", s)
    if m_kmid:
        base = float(m_kmid.group(1).replace(",", ".")) + float("0." + m_kmid.group(2))
        return base * 1_000.0, 1

    m_num = re.search(r"\d+(?:[.,]\d+)?(?:\s+\d{3})*", s)
    if not m_num:
        return 0.0, has_unit
    num_str = re.sub(r"(?<=\d)\s+(?=\d{3}\b)", "", m_num.group(0)).replace(",", ".")
    try:
        return float(num_str) * mult, has_unit
    except ValueError:
        return 0.0, has_unit


def trim_span_offsets(text: str, start: int, end: int) -> tuple[int, int, str]:
    s, e = start, end
    while True:
        prev = (s, e)
        sub = text[s:e]
        m_lead = LEADING_TRIM_RE.match(sub)
        if m_lead:
            s += m_lead.end()
        sub = text[s:e]
        m_trail = TRAILING_TRIM_RE.search(sub)
        if m_trail:
            e -= len(m_trail.group(0))
        while s < e and text[s].isspace():
            s += 1
        while e > s and text[e - 1].isspace():
            e -= 1
        if (s, e) == prev:
            break
    return s, e, text[s:e]


def extract_dialog_candidates(row, has_target: bool = False) -> list[CandRow]:
    try:
        messages = json.loads(row.payload)
    except Exception:
        return []
    if not isinstance(messages, list):
        return []

    target = None
    if has_target:
        t_raw = getattr(row, "target", None)
        if pd.notna(t_raw) and str(t_raw) != "NONE":
            target = str(t_raw)

    buyer_indices = [i for i, m in enumerate(messages) if isinstance(m, dict) and is_buyer_side(m.get("side"))]
    buyer_cnt = max(1, len(buyer_indices))
    n_msgs = max(1, len(messages))

    out: list[CandRow] = []
    seen = set()
    cid = 0

    for i, m in enumerate(messages):
        if not isinstance(m, dict) or not is_buyer_side(m.get("side")):
            continue
        text = str(m.get("text", ""))
        if not text.strip():
            continue

        date_spans = [(dm.start(), dm.end()) for dm in DATE_TIME_RE.finditer(text)]
        seller_after = int(any(isinstance(x, dict) and not is_buyer_side(x.get("side")) for x in messages[i + 1 :]))

        for match in SPAN_RE.finditer(text):
            s, e, span = trim_span_offsets(text, match.start(), match.end())
            if not span or (i, s, e) in seen:
                continue
            seen.add((i, s, e))

            is_date = int(any(s < de and e > ds for ds, de in date_spans))
            left = text[max(0, s - 30) : s]
            right = text[e : min(len(text), e + 25)]
            has_noise = int(bool(NOISE_CTX_RE.search(left) or NOISE_CTX_RE.search(right)))
            val_est, has_unit = estimate_value(span)

            # Контекстное окно вокруг спана + вертикаль + роль
            ctx = f"[{row.vertical}] {left} <<{span}>> {right}"
            is_exact_target = int(target is not None and span == target)

            out.append(
                CandRow(
                    chat_id=str(row.chat_id),
                    vertical=str(row.vertical),
                    cand_idx=cid,
                    msg_idx=i,
                    start=s,
                    end=e,
                    span=span,
                    value_est=val_est,
                    has_unit=has_unit,
                    is_date_overlap=is_date,
                    has_noise_ctx=has_noise,
                    rel_pos=i / n_msgs,
                    buyer_msgs_cnt=buyer_cnt,
                    seller_after=seller_after,
                    ctx_text=ctx,
                    label_stage1=is_exact_target,
                    label_stage2=is_exact_target,
                )
            )
            cid += 1

    return out


def build_candidate_df(df: pd.DataFrame, has_target: bool) -> pd.DataFrame:
    rows = []
    for row in df.itertuples(index=False):
        rows.extend(extract_dialog_candidates(row, has_target=has_target))
    if not rows:
        return pd.DataFrame(columns=[f.name for f in CandRow.__dataclass_fields__.values()])
    return pd.DataFrame([asdict(r) for r in rows])


def compute_macro_f1(df_true: pd.DataFrame, preds: pd.Series) -> tuple[float, dict[str, float]]:
    stats = defaultdict(lambda: [0, 0, 0])
    for v, t, p in zip(df_true["vertical"], df_true["target"].fillna("NONE").astype(str), preds):
        t_has = t != "NONE"
        p_has = p != "NONE"
        if p_has:
            stats[v][0] += 1
        if t_has:
            stats[v][1] += 1
        if t_has and p_has and p == t:
            stats[v][2] += 1
    f1_by_v = {
        v: (2 * stats[v][2] / (stats[v][0] + stats[v][1])) if (stats[v][0] + stats[v][1]) > 0 else 0.0
        for v in VERTICALS
    }
    return sum(f1_by_v.values()) / len(VERTICALS), f1_by_v


def fit_oof_stage1(cand_train: pd.DataFrame, cand_val: pd.DataFrame, cand_test: pd.DataFrame):
    chat_labels = cand_train.groupby("chat_id")["label_stage1"].max()
    unique_chats = chat_labels.index.to_numpy()
    y_chats = chat_labels.to_numpy()

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_prob = np.zeros(len(cand_train), dtype=np.float32)

    num_cols = ["value_est", "has_unit", "is_date_overlap", "has_noise_ctx", "rel_pos", "seller_after"]

    val_probs_folds = []
    test_probs_folds = []

    for fold, (tr_idx, va_idx) in enumerate(skf.split(unique_chats, y_chats)):
        tr_chats = set(unique_chats[tr_idx])
        va_chats = set(unique_chats[va_idx])

        tr_mask = cand_train["chat_id"].isin(tr_chats).to_numpy()
        va_mask = cand_train["chat_id"].isin(va_chats).to_numpy()

        vec = TfidfVectorizer(ngram_range=(1, 2), max_features=25000, sublinear_tf=True)
        X_tr_txt = vec.fit_transform(cand_train.loc[tr_mask, "ctx_text"])
        X_tr = hstack([X_tr_txt, cand_train.loc[tr_mask, num_cols].to_numpy(dtype=np.float32)])
        y_tr = cand_train.loc[tr_mask, "label_stage1"].to_numpy()

        clf = LogisticRegression(max_iter=500, class_weight="balanced", C=1.5)
        clf.fit(X_tr, y_tr)

        X_va = hstack([
            vec.transform(cand_train.loc[va_mask, "ctx_text"]),
            cand_train.loc[va_mask, num_cols].to_numpy(dtype=np.float32),
        ])
        oof_prob[va_mask] = clf.predict_proba(X_va)[:, 1]

        if len(cand_val) > 0:
            X_val = hstack([
                vec.transform(cand_val["ctx_text"]),
                cand_val[num_cols].to_numpy(dtype=np.float32),
            ])
            val_probs_folds.append(clf.predict_proba(X_val)[:, 1])

        if len(cand_test) > 0:
            X_tst = hstack([
                vec.transform(cand_test["ctx_text"]),
                cand_test[num_cols].to_numpy(dtype=np.float32),
            ])
            test_probs_folds.append(clf.predict_proba(X_tst)[:, 1])

    cand_train = cand_train.copy()
    cand_train["p_stage1"] = oof_prob

    cand_val = cand_val.copy()
    cand_val["p_stage1"] = np.mean(val_probs_folds, axis=0) if val_probs_folds else np.zeros(len(cand_val))

    cand_test = cand_test.copy()
    cand_test["p_stage1"] = np.mean(test_probs_folds, axis=0) if test_probs_folds else np.zeros(len(cand_test))

    return cand_train, cand_val, cand_test


def add_dialog_features(cand_df: pd.DataFrame) -> pd.DataFrame:
    if len(cand_df) == 0:
        return cand_df
    df = cand_df.copy()
    grp = df.groupby("chat_id")
    df["max_val_in_chat"] = grp["value_est"].transform("max").replace(0, 1.0)
    df["val_ratio_to_max"] = df["value_est"] / df["max_val_in_chat"]
    df["max_p1_in_chat"] = grp["p_stage1"].transform("max")
    df["p1_diff_from_max"] = df["p_stage1"] - df["max_p1_in_chat"]
    df["cand_count"] = grp["cand_idx"].transform("count")
    df["vertical_id"] = df["vertical"].map({v: i for i, v in enumerate(VERTICALS)}).fillna(-1)
    return df


def decode_predictions(df_base: pd.DataFrame, cand_scored: pd.DataFrame, thresholds: dict[str, float]) -> pd.Series:
    best_by_chat = {}
    if len(cand_scored) > 0:
        sorted_c = cand_scored.sort_values("p_stage2", ascending=False)
        for row in sorted_c.itertuples(index=False):
            if row.chat_id not in best_by_chat:
                best_by_chat[row.chat_id] = (row.span, float(row.p_stage2))

    preds = []
    for row in df_base.itertuples(index=False):
        cid = str(row.chat_id)
        v = str(row.vertical)
        tau = thresholds.get(v, 0.5)
        if cid in best_by_chat and best_by_chat[cid][1] >= tau:
            preds.append(best_by_chat[cid][0])
        else:
            preds.append("NONE")
    return pd.Series(preds)

def diagnose_vertical(
    df_true: pd.DataFrame,
    preds: pd.Series,
    cand_df: pd.DataFrame | None = None,
) -> dict[str, dict[str, float | int]]:
    targets = df_true["target"].fillna("NONE").astype(str).reset_index(drop=True)
    verticals = df_true["vertical"].astype(str).reset_index(drop=True)
    pred_s = preds.fillna("NONE").astype(str).reset_index(drop=True)

    oracle_by_chat: dict[str, set[str]] = defaultdict(set)
    if cand_df is not None and len(cand_df) > 0:
        for r in cand_df.itertuples(index=False):
            oracle_by_chat[str(r.chat_id)].add(str(r.span))

    report: dict[str, dict[str, float | int]] = {}
    for v in VERTICALS:
        mask = verticals == v
        t_v = targets[mask]
        p_v = pred_s[mask]
        c_v = df_true.loc[mask, "chat_id"].astype(str).reset_index(drop=True)

        P = int((p_v != "NONE").sum())
        T = int((t_v != "NONE").sum())
        C = int(((p_v != "NONE") & (p_v == t_v)).sum())
        FP_none = int(((p_v != "NONE") & (t_v == "NONE")).sum())
        wrong_span = int(((p_v != "NONE") & (t_v != "NONE") & (p_v != t_v)).sum())
        FN = int(((p_v == "NONE") & (t_v != "NONE")).sum())
        f1 = (2.0 * C / (P + T)) if (P + T) > 0 else 0.0

        oracle_hits = 0
        if T > 0 and cand_df is not None:
            for cid, tgt in zip(c_v, t_v):
                if tgt != "NONE" and tgt in oracle_by_chat.get(cid, ()):
                    oracle_hits += 1
        oracle_recall = (oracle_hits / T) if T > 0 else 1.0

        report[v] = {
            "n": int(mask.sum()),
            "P": P,
            "T": T,
            "C": C,
            "FP_none": FP_none,
            "wrong_span": wrong_span,
            "FN": FN,
            "oracle_recall": round(oracle_recall, 4),
            "F1": round(f1, 4),
        }
    return report


def tune_thresholds_per_vertical(
    val_df: pd.DataFrame,
    cand_val: pd.DataFrame,
) -> tuple[dict[str, float], dict[str, float]]:
    thresholds: dict[str, float] = {}
    best_f1_by_v: dict[str, float] = {}

    # Шаг 0.01 вплоть до 0.99 + явный режим "всегда NONE" (1.01)
    grid = list(np.round(np.linspace(0.20, 0.99, 80), 3)) + [1.01]

    targets_all = val_df["target"].fillna("NONE").astype(str)
    for v in VERTICALS:
        mask = val_df["vertical"] == v
        sub_val = val_df.loc[mask].reset_index(drop=True)
        sub_t = targets_all.loc[mask].reset_index(drop=True)
        sub_cand = cand_val[cand_val["vertical"] == v]

        best_tau, best_f1 = 0.5, -1.0
        for tau in grid:
            preds = decode_predictions(sub_val, sub_cand, {v: float(tau)}).reset_index(drop=True)
            P = int((preds != "NONE").sum())
            T = int((sub_t != "NONE").sum())
            C = int(((preds != "NONE") & (preds == sub_t)).sum())
            f1 = (2.0 * C / (P + T)) if (P + T) > 0 else 0.0
            # При равенстве F1 берём более высокий порог (меньше лишних FP на NONE)
            if f1 > best_f1 or (abs(f1 - best_f1) < 1e-12 and tau > best_tau):
                best_f1, best_tau = f1, float(tau)

        thresholds[v] = best_tau
        best_f1_by_v[v] = best_f1

    return thresholds, best_f1_by_v


def save_predictions_csv(chat_ids, preds, path: str) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter=",", quoting=csv.QUOTE_MINIMAL)
        writer.writerow(["chat_id", "target_price"])
        for cid, pred in zip(chat_ids, preds):
            val = pred if (pred is not None and str(pred) != "") else "NONE"
            writer.writerow([str(cid), str(val)])


def main() -> None:
    train_df = pd.read_csv("train.csv", dtype={"chat_id": str}, encoding="utf-8")
    val_df = pd.read_csv("val.csv", dtype={"chat_id": str}, encoding="utf-8")
    test_df = pd.read_csv("test.csv", dtype={"chat_id": str}, encoding="utf-8")

    cand_train = build_candidate_df(train_df, has_target=True)
    cand_val = build_candidate_df(val_df, has_target=True)
    cand_test = build_candidate_df(test_df, has_target=False)

    # Этап 1: OOF-вероятности кандидатов
    cand_train, cand_val, cand_test = fit_oof_stage1(cand_train, cand_val, cand_test)

    # Признаки уровня диалога для Этапа 2
    cand_train = add_dialog_features(cand_train)
    cand_val = add_dialog_features(cand_val)
    cand_test = add_dialog_features(cand_test)

    stage2_cols = [
        "p_stage1",
        "value_est",
        "val_ratio_to_max",
        "p1_diff_from_max",
        "cand_count",
        "has_unit",
        "is_date_overlap",
        "has_noise_ctx",
        "rel_pos",
        "seller_after",
        "vertical_id",
    ]

    # Этап 2: агрегатор по диалогу
    agg = HistGradientBoostingClassifier(
        max_iter=250,
        learning_rate=0.05,
        max_depth=6,
        min_samples_leaf=30,
        random_state=42,
    )
    agg.fit(cand_train[stage2_cols], cand_train["label_stage2"])

    cand_val["p_stage2"] = agg.predict_proba(cand_val[stage2_cols])[:, 1]

    cand_test["p_stage2"] = agg.predict_proba(cand_test[stage2_cols])[:, 1]

    # Калибровка порога NONE по каждой вертикали на val.csv
    thresholds, best_f1_by_v = tune_thresholds_per_vertical(val_df, cand_val)
    print("Tuned NONE thresholds:", {k: round(v, 3) for k, v in thresholds.items()})
    print("Tuned VAL F1 (grid):", {k: round(v, 4) for k, v in best_f1_by_v.items()})

    val_preds = decode_predictions(val_df, cand_val, thresholds)
    report = diagnose_vertical(val_df, val_preds, cand_val)
    for v, stats in report.items():
        print(f"  {v:10s}: {stats}")
    save_predictions_csv(val_df["chat_id"], val_preds, "val_answers.csv")
    print("Saved val_answers.csv")
    test_preds = decode_predictions(test_df, cand_test, thresholds)
    save_predictions_csv(test_df["chat_id"], test_preds, "answer.csv")
    print("Saved answer.csv")

    macro_f1, by_v = compute_macro_f1(val_df, val_preds)
    print(f"VAL Macro-F1: {macro_f1:.4f}")
    for v in VERTICALS:
        print(f"  {v:10s}: {by_v[v]:.4f}")


if __name__ == "__main__":
    main()
