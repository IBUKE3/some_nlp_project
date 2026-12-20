import csv
import json
import re
from collections import defaultdict
from dataclasses import dataclass
import pandas as pd

VERTICALS = ["Goods", "Transport", "Realty", "Services"]

NOISE_RE = re.compile(
    r"(доставк\w*|сдэк|авито\s*доставк\w*|почт\w*|курьер\w*|обмен\w*|доплат\w*|"
    r"скид\w*|комисс\w*|рассрочк\w*|залог\w*|депозит\w*|пробег\w*|год\w*|размер\w*|тел\w*)",
    re.IGNORECASE,
)

# Число с опциональной разрядностью/валютой (включая "12,5", "1.5", "15 000", "12к5")
NUM_SPAN_RE = re.compile(
    r"(?<!\w)"
    r"(?P<num>\d+(?:[.,]\d+)?(?:\s+\d{3})*)"
    r"(?:(?P<k_mid>[кk])(?P<frac>\d+))?"
    r"(?:\s*(?P<unit>к|k|тыс\.?|тысяч\w*|т\.?р\.?|млн|лям\w*|руб\w*|₽|р\.?))?"
    r"(?!\w)",
    re.IGNORECASE,
)

# Диапазоны вида "10-12", "10–12к", "10 до 15"
RANGE_RE = re.compile(
    r"(?P<lo>\d+(?:[.,]\d+)?(?:\s+\d{3})*)"
    r"\s*(?:[-–—~]|до)\s*"
    r"(?P<hi>\d+(?:[.,]\d+)?(?:\s+\d{3})*)"
    r"(?:\s*(?P<unit>к|k|тыс\.?|тысяч\w*|т\.?р\.?|млн|лям\w*|руб\w*|₽|р\.?))?",
    re.IGNORECASE,
)

LEADING_TRIM_RE = re.compile(
    r"^(?:ну\s+|а\s+|и\s+)?(?:за|до|максимум|потолок|не\s+больше|около|где-то|примерно|от|по)\s+",
    re.IGNORECASE,
)
TRAILING_TRIM_RE = re.compile(r"[\s\?\.!,;:]+$")


@dataclass
class Candidate:
    span: str
    value: float
    msg_idx: int
    has_unit: bool
    is_range_hi: bool = False


def is_buyer_side(side) -> bool:
    if isinstance(side, bool):
        return not side
    if isinstance(side, (int, float)):
        return side == 0
    if isinstance(side, str):
        return side.strip().lower() in {"false", "0", "buyer"}
    return False


def parse_number(raw: str) -> float | None:
    s = raw.strip().lower().replace("\xa0", " ")
    s = re.sub(r"(?<=\d)\s+(?=\d{3}\b)", "", s)
    s = s.replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return None


def unit_multiplier(unit_text: str) -> float:
    u = unit_text.strip().lower()
    if not u:
        return 1.0
    if u in {"к", "k", "тыс", "тыс.", "тысяч", "тысяча", "тысячи", "т.р", "т.р."}:
        return 1_000.0
    if u.startswith("млн") or u.startswith("лям"):
        return 1_000_000.0
    return 1.0


def clean_span(span: str) -> str:
    s = span.strip(" \t\r\n")
    while True:
        prev = s
        s = LEADING_TRIM_RE.sub("", s)
        s = TRAILING_TRIM_RE.sub("", s)
        s = s.strip()
        if s == prev:
            break
    return s


def is_noisy_context(text: str, start: int, end: int) -> bool:
    left = text[max(0, start - 30) : start]
    right = text[end : min(len(text), end + 20)]
    if NOISE_RE.search(left) or NOISE_RE.search(right):
        return True
    # Размеры типа "10x20" или "10 × 20"
    if re.search(r"[xх×]\s*$", left) or re.match(r"^\s*[xх×]", right):
        return True
    return False


def extract_candidates_from_message(text: str, msg_idx: int, vertical: str) -> list[Candidate]:
    cands: list[Candidate] = []

    # 1. Диапазоны: берём верхнюю границу как отдельного кандидата
    for m in RANGE_RE.finditer(text):
        start, end = m.span()
        if is_noisy_context(text, start, end):
            continue
        hi_raw = m.group("hi")
        unit_raw = m.group("unit") or ""
        hi_val = parse_number(hi_raw)
        if hi_val is None:
            continue
        mult = unit_multiplier(unit_raw)
        span = clean_span(f"{hi_raw} {unit_raw}".strip() if unit_raw else hi_raw)
        # Если в исходном тексте верхняя граница идёт с единицей в конце, пробуем забрать точный срез
        exact_hi = re.search(re.escape(hi_raw) + r"(?:\s*(?:к|k|тыс\.?|тысяч\w*|т\.?р\.?|млн|лям\w*|руб\w*|₽|р\.?))?", text[start:end], re.I)
        if exact_hi:
            span = clean_span(exact_hi.group(0))
        if span:
            cands.append(Candidate(span=span, value=hi_val * mult, msg_idx=msg_idx, has_unit=bool(unit_raw), is_range_hi=True))

    # 2. Одиночные числа (с валютой/разрядностью и без)
    for m in NUM_SPAN_RE.finditer(text):
        start, end = m.span()
        if is_noisy_context(text, start, end):
            continue

        raw_span = text[start:end]
        span = clean_span(raw_span)
        if not span:
            continue

        num_val = parse_number(m.group("num"))
        if num_val is None:
            continue

        k_mid = m.group("k_mid")
        frac = m.group("frac")
        unit_raw = m.group("unit") or ""

        if k_mid and frac:
            # Например, 12к5 -> 12500
            frac_val = float(f"0.{frac}")
            val = (num_val + frac_val) * 1_000.0
            has_unit = True
        else:
            mult = unit_multiplier(unit_raw)
            has_unit = bool(unit_raw)
            val = num_val * mult

        # Отсекаем явные годы для «голых» чисел
        if not has_unit and 1900 <= val <= 2035 and vertical != "Realty":
            continue

        # Лёгкая эвристика для «голых» малых чисел (в торге часто пишут "15", "20", "1,5")
        if not has_unit:
            if vertical == "Realty" and val < 10:
                continue
            if vertical in {"Goods", "Services", "Transport"} and val < 1.0:
                continue

        cands.append(Candidate(span=span, value=val, msg_idx=msg_idx, has_unit=has_unit))

    return cands


def predict_dialog(payload_str: str, vertical: str) -> str:
    try:
        messages = json.loads(payload_str)
    except Exception:
        return "NONE"
    if not isinstance(messages, list):
        return "NONE"

    all_cands: list[Candidate] = []
    for i, msg in enumerate(messages):
        if not isinstance(msg, dict):
            continue
        if not is_buyer_side(msg.get("side")):
            continue
        text = str(msg.get("text", ""))
        if not text.strip():
            continue
        all_cands.extend(extract_candidates_from_message(text, i, vertical))

    if not all_cands:
        return "NONE"

    # Небольшой бонус за явную разрядность/валюту, но не блокируем «голые» цены
    best = max(
        all_cands,
        key=lambda c: (
            c.value * (1.2 if c.has_unit else 1.0),
            c.has_unit,
            c.msg_idx,
        ),
    )
    return best.span if best.span else "NONE"


def compute_macro_f1(df_true: pd.DataFrame, preds: pd.Series) -> tuple[float, dict[str, float]]:
    stats = defaultdict(lambda: [0, 0, 0])  # [P, T, C]
    for v, t, p in zip(df_true["vertical"], df_true["target"].fillna("NONE").astype(str), preds):
        t_has = t != "NONE"
        p_has = p != "NONE"
        if p_has:
            stats[v][0] += 1
        if t_has:
            stats[v][1] += 1
        if t_has and p_has and p == t:
            stats[v][2] += 1

    f1_by_v = {}
    for v in VERTICALS:
        p_cnt, t_cnt, c_cnt = stats[v]
        f1_by_v[v] = (2 * c_cnt / (p_cnt + t_cnt)) if (p_cnt + t_cnt) > 0 else 0.0
    return sum(f1_by_v.values()) / len(VERTICALS), f1_by_v

def save_predictions_csv(chat_ids, preds, path: str) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter=",", quoting=csv.QUOTE_MINIMAL)
        writer.writerow(["chat_id", "target_price"])
        for cid, pred in zip(chat_ids, preds):
            val = pred if (pred is not None and str(pred) != "") else "NONE"
            writer.writerow([str(cid), str(val)])


def main() -> None:
    val_df = pd.read_csv("val.csv", dtype={"chat_id": str}, encoding="utf-8")
    val_preds = [
        predict_dialog(row.payload, row.vertical)
        for row in val_df.itertuples(index=False)
    ]
    pred_s = pd.Series(val_preds)

    save_predictions_csv(val_df["chat_id"], val_preds, "val_answer_regex.csv")
    print("Saved val_answer_regex.csv")

    print(
        f"VAL non-NONE rate: {(pred_s != 'NONE').mean():.3f} "
        f"| TRUE non-NONE: {(val_df['target'].fillna('NONE') != 'NONE').mean():.3f}"
    )
    macro_f1, by_v = compute_macro_f1(val_df, pred_s)
    print(f"VAL Macro-F1: {macro_f1:.4f}")
    for v in VERTICALS:
        print(f"  {v:10s}: {by_v[v]:.4f}")

    test_df = pd.read_csv("test.csv", dtype={"chat_id": str}, encoding="utf-8")
    test_preds = [
        predict_dialog(row.payload, row.vertical)
        for row in test_df.itertuples(index=False)
    ]
    save_predictions_csv(test_df["chat_id"], test_preds, "answer_regex.csv")
    print("Saved answer_regex.csv")


if __name__ == "__main__":
    main()
