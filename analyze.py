#!/usr/bin/env python3
"""Shampoo ingredient clustering + category/weight analysis."""

import json
import re
import unicodedata
from collections import Counter
from datetime import datetime
from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.rcParams['font.family'] = ['Hiragino Sans', 'AppleGothic', 'sans-serif']
import matplotlib.pyplot as plt
import seaborn as sns

from classify import classify

DATA_DIR = Path(__file__).parent / "data"
OUTPUT_ROOT_DIR = Path(__file__).parent / "output"
OUTPUT_ROOT_DIR.mkdir(exist_ok=True)

PRODUCT_LABELS = {
    "8 the thalasso moist": "タラソ(8th)",
    "davines naturaltech r": "Davines R",
    "davines naturaltech rn": "Davines RN",
    "lipolabo sleek repair": "LIPOLABO",
    "milbon smooth": "Milbon Smooth",
    "plus tommorw moist": "plus tommorw moist",
    "refa beautech": "ReFa BeauTech",
}

# Display order for weight layers
WEIGHT_LABELS = {
    0: "基剤・補助 (w=0)",
    1: "界面活性剤 (w=1)",
    2: "機能性成分 (w=2)",
    3: "高機能・特殊 (w=3)",
}
WEIGHT_COLORS = {0: "#d9d9d9", 1: "#aec6e8", 2: "#6baed6", 3: "#08519c"}


# ─────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────

def normalize_ingredient(s: str) -> str:
    s = s.strip().replace("　", "").replace(" ", "")
    return unicodedata.normalize("NFKC", s)


def normalize_product_key(name: str) -> str:
    normalized = unicodedata.normalize("NFKC", name).lower()
    normalized = re.sub(r"[-_]+", " ", normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return normalized


def derive_product_label(name: str) -> str:
    key = normalize_product_key(name)
    if key in PRODUCT_LABELS:
        return PRODUCT_LABELS[key]
    return " ".join(part.capitalize() if not part.isupper() else part for part in key.split())


def build_product_codes(labels: list[str]) -> dict[str, str]:
    digits = max(2, len(str(len(labels))))
    return {label: f"P{i:0{digits}d}" for i, label in enumerate(labels, start=1)}


def tokenize_ingredients(raw: str) -> list[str]:
    text = raw.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return []

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if lines and normalize_ingredient(lines[0]) in {"成分", "全成分"}:
        lines = lines[1:]

    tokens = ",".join(lines).split(",")
    merged: list[str] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i].strip()
        if not tok:
            i += 1
            continue
        if tok.isdigit() and i + 1 < len(tokens):
            merged.append(tok + "," + tokens[i + 1].strip())
            i += 2
            continue
        if i + 1 < len(tokens) and re.search(r"-\d+$", tok) and re.match(r"^\d+-", tokens[i + 1].strip()):
            merged.append(tok + "," + tokens[i + 1].strip())
            i += 2
            continue
        normalized = normalize_ingredient(tok)
        if normalized not in {"成分", "全成分"}:
            merged.append(normalized)
        i += 1
    return merged


def ensure_unique_label(label: str, existing: set[str]) -> str:
    if label not in existing:
        return label
    suffix = 2
    while f"{label} ({suffix})" in existing:
        suffix += 1
    return f"{label} ({suffix})"


def load_ingredients() -> dict[str, list[str]]:
    products = {}
    used_labels: set[str] = set()
    for path in sorted(DATA_DIR.iterdir()):
        if not path.is_file():
            continue
        raw = path.read_text(encoding="utf-8").strip()
        if not raw:
            continue  # skip empty files
        label = ensure_unique_label(derive_product_label(path.stem), used_labels)
        items = tokenize_ingredients(raw)
        products[label] = items
        used_labels.add(label)
    return products


# ─────────────────────────────────────────────
# Jaccard / layering helpers
# ─────────────────────────────────────────────

def jaccard(a: set, b: set) -> float:
    u = len(a | b)
    return len(a & b) / u if u else 0.0


def compute_jaccard_matrix(products: dict) -> pd.DataFrame:
    labels = list(products.keys())
    sets = {k: set(v) for k, v in products.items()}
    data = [[jaccard(sets[a], sets[b]) for b in labels] for a in labels]
    return pd.DataFrame(data, index=labels, columns=labels)


def layer_by_commonality(products: dict) -> dict[str, set]:
    n = len(products)
    counts = Counter()
    for ingredients in products.values():
        counts.update(set(ingredients))

    layers: dict[str, set] = {}
    for count in range(n, 0, -1):
        key = f"全{n}製品共通" if count == n else f"{count}製品共通"
        layers[key] = {ingredient for ingredient, freq in counts.items() if freq == count}
    return layers


# ─────────────────────────────────────────────
# Classification-aware analysis
# ─────────────────────────────────────────────

def build_ingredient_table(products: dict) -> pd.DataFrame:
    """All unique ingredients with category, weight, and per-product presence."""
    all_ings = sorted(set(ing for ings in products.values() for ing in ings))
    rows = []
    for ing in all_ings:
        cat, w = classify(ing)
        row = {"成分": ing, "カテゴリ": cat, "重み": w}
        for prod, ings in products.items():
            row[prod] = int(ing in ings)
        rows.append(row)
    return pd.DataFrame(rows)


def build_normalized_product_table(products: dict) -> pd.DataFrame:
    rows = []
    for product, ingredients in products.items():
        for order, ingredient in enumerate(ingredients, start=1):
            category, weight = classify(ingredient)
            rows.append({
                "製品": product,
                "順序": order,
                "成分": ingredient,
                "カテゴリ": category,
                "重み": weight,
            })
    return pd.DataFrame(rows)


def product_weight_summary(df: pd.DataFrame, products: dict) -> pd.DataFrame:
    """Per-product: total ingredients, weighted sum, active count (w>=2), active ratio."""
    prod_labels = list(products.keys())
    rows = []
    for prod in prod_labels:
        sub = df[df[prod] == 1]
        total = len(sub)
        w_sum = sub["重み"].sum()
        active = len(sub[sub["重み"] >= 2])
        rows.append({
            "製品": prod,
            "総成分数": total,
            "重みの合計": w_sum,
            "機能性成分数 (w≥2)": active,
            "機能性成分率": f"{active/total*100:.1f}%" if total else "0%",
        })
    return pd.DataFrame(rows).set_index("製品")


# ─────────────────────────────────────────────
# Printing
# ─────────────────────────────────────────────

def print_ingredient_table(df: pd.DataFrame, products: dict):
    prod_labels = list(products.keys())
    product_codes = build_product_codes(prod_labels)
    print("\n" + "=" * 80)
    print("【全成分一覧（カテゴリ・重みづけ）】")
    header = f"{'成分':<48} {'カテゴリ':<20} {'重み'}"
    print(header)
    print("-" * 80)
    print("製品コード:", ", ".join(f"{code}={label}" for label, code in product_codes.items()))
    prev_w = None
    for _, row in df.sort_values(["重み", "カテゴリ", "成分"], ascending=[False, True, True]).iterrows():
        if row["重み"] != prev_w:
            print(f"\n  ▶ weight={row['重み']}  {WEIGHT_LABELS[row['重み']]}")
            prev_w = row["重み"]
        presence = " ".join(product_codes[p] if row[p] else " " * len(product_codes[p]) for p in prod_labels)
        print(f"  {row['成分']:<46} {row['カテゴリ']:<20}  [{presence}]")

    unclassified = df[df["カテゴリ"] == "未分類"]
    if len(unclassified):
        print(f"\n⚠ 未分類成分 ({len(unclassified)}個): classify.pyに追加してください")
        for _, row in unclassified.iterrows():
            print(f"  - {row['成分']}")


def print_weight_summary(summary: pd.DataFrame):
    print("\n" + "=" * 80)
    print("【製品別 有効成分スコアサマリー】")
    print(summary.to_string())


# ─────────────────────────────────────────────
# Plots
# ─────────────────────────────────────────────

def plot_weight_breakdown(df: pd.DataFrame, products: dict, output_dir: Path):
    """Stacked bar: per product, count of ingredients by weight tier."""
    prod_labels = list(products.keys())
    weights = [0, 1, 2, 3]

    counts = {w: [] for w in weights}
    for prod in prod_labels:
        sub = df[df[prod] == 1]
        for w in weights:
            counts[w].append(len(sub[sub["重み"] == w]))

    fig_width = max(9, len(prod_labels) * 1.2)
    fig, ax = plt.subplots(figsize=(fig_width, 5))
    bottoms = [0] * len(prod_labels)
    for w in weights:
        bars = ax.bar(prod_labels, counts[w], bottom=bottoms,
                      color=WEIGHT_COLORS[w], label=WEIGHT_LABELS[w],
                      edgecolor="white", linewidth=0.6)
        for i, (bot, cnt) in enumerate(zip(bottoms, counts[w])):
            if cnt > 0:
                ax.text(i, bot + cnt / 2, str(cnt),
                        ha="center", va="center", fontsize=9,
                        color="white" if w >= 2 else "#333")
        bottoms = [b + c for b, c in zip(bottoms, counts[w])]

    ax.set_ylabel("成分数")
    ax.set_title("製品別 成分の重みづけ内訳", fontsize=13)
    ax.legend(loc="upper right", fontsize=9)
    rotation = 15 if len(prod_labels) <= 6 else 30
    plt.xticks(rotation=rotation, ha="right")
    plt.tight_layout()
    out = output_dir / "weight_breakdown.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"重みづけ内訳 → {out}")
    plt.close()


def plot_category_heatmap(df: pd.DataFrame, products: dict, output_dir: Path):
    """Heatmap: category × product, showing count of ingredients per cell."""
    prod_labels = list(products.keys())
    cats = (df.groupby("カテゴリ")["重み"].first()
            .sort_values(ascending=False).index.tolist())

    data = {}
    for prod in prod_labels:
        sub = df[df[prod] == 1]
        data[prod] = sub.groupby("カテゴリ").size()

    matrix = pd.DataFrame(data, index=cats).fillna(0).astype(int)

    # Annotate with weight info
    weight_map = df.drop_duplicates("カテゴリ").set_index("カテゴリ")["重み"]
    row_labels = [f"{c}  (w={weight_map.get(c,'?')})" for c in cats]

    fig_width = max(8, len(prod_labels) * 1.2)
    fig, ax = plt.subplots(figsize=(fig_width, max(5, len(cats) * 0.55)))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        linewidths=0.4,
        linecolor="#ddd",
        ax=ax,
        yticklabels=row_labels,
    )
    ax.set_title("カテゴリ × 製品 成分数", fontsize=12)
    ax.set_ylabel("")
    rotation = 20 if len(prod_labels) <= 6 else 35
    plt.xticks(rotation=rotation, ha="right")
    plt.tight_layout()
    out = output_dir / "category_heatmap.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"カテゴリヒートマップ → {out}")
    plt.close()


def plot_active_ratio(df: pd.DataFrame, products: dict, output_dir: Path):
    """Bar chart: active ingredient ratio (w>=2) per product."""
    prod_labels = list(products.keys())
    ratios, counts, totals = [], [], []
    for prod in prod_labels:
        sub = df[df[prod] == 1]
        total = len(sub)
        active = len(sub[sub["重み"] >= 2])
        ratios.append(active / total * 100 if total else 0)
        counts.append(active)
        totals.append(total)

    fig_width = max(8, len(prod_labels) * 1.1)
    fig, ax = plt.subplots(figsize=(fig_width, 4))
    colors = ["#2196F3" if r >= 40 else "#90CAF9" for r in ratios]
    bars = ax.bar(prod_labels, ratios, color=colors, edgecolor="white")
    for bar, cnt, tot in zip(bars, counts, totals):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.8,
                f"{cnt}/{tot}", ha="center", va="bottom", fontsize=10)
    ax.set_ylabel("機能性成分率 (%)")
    ax.set_title("機能性成分率（weight≥2の成分 / 総成分数）", fontsize=12)
    ax.set_ylim(0, 100)
    rotation = 15 if len(prod_labels) <= 6 else 30
    plt.xticks(rotation=rotation, ha="right")
    plt.tight_layout()
    out = output_dir / "active_ratio.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"機能性成分率 → {out}")
    plt.close()


def plot_jaccard(jaccard_df: pd.DataFrame, output_dir: Path):
    n = len(jaccard_df.index)
    fig_width = max(7, n * 0.9)
    fig_height = max(6, n * 0.75)
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    mask = pd.DataFrame(False, index=jaccard_df.index, columns=jaccard_df.columns)
    for i in range(len(mask)):
        for j in range(i):
            mask.iloc[i, j] = True
    sns.heatmap(jaccard_df, annot=True, fmt=".2f", cmap="YlOrRd",
                vmin=0, vmax=1, mask=mask, ax=ax, linewidths=0.5)
    ax.set_title("Jaccard類似度（成分の重複率）", fontsize=12)
    rotation = 0 if n <= 6 else 30
    plt.xticks(rotation=rotation, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    out = output_dir / "jaccard.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Jaccard図 → {out}")
    plt.close()


# ─────────────────────────────────────────────
# Export
# ─────────────────────────────────────────────

def make_run_output_dir(now: datetime | None = None) -> Path:
    timestamp = (now or datetime.now()).strftime("%Y-%m-%d-%H%M%S")
    output_dir = OUTPUT_ROOT_DIR / timestamp
    output_dir.mkdir(parents=True, exist_ok=False)
    return output_dir


def export_dataframe(df: pd.DataFrame, output_path: Path, label: str):
    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"{label} → {output_path}")


def export_summary(summary: pd.DataFrame, output_dir: Path):
    output_path = output_dir / "product_weight_summary.csv"
    summary.reset_index().to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"製品別サマリーCSV → {output_path}")


def export_jaccard_matrix(jaccard_df: pd.DataFrame, output_dir: Path):
    output_path = output_dir / "jaccard_matrix.csv"
    jaccard_df.to_csv(output_path, encoding="utf-8-sig")
    print(f"Jaccard CSV → {output_path}")


def export_layers(layers: dict[str, set], output_dir: Path):
    output_path = output_dir / "layers.json"
    payload = {key: sorted(values) for key, values in layers.items()}
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"共通成分JSON → {output_path}")


def export_run_metadata(products: dict[str, list[str]], output_dir: Path, run_at: datetime):
    output_path = output_dir / "run_metadata.txt"
    lines = [
        f"run_at={run_at.isoformat(timespec='seconds')}",
        f"input_dir={DATA_DIR}",
        f"product_count={len(products)}",
    ]
    lines.extend(f"product={label}, ingredient_count={len(items)}" for label, items in products.items())
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"実行メタデータ → {output_path}")


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

def main():
    run_at = datetime.now()
    products = load_ingredients()
    if not products:
        raise ValueError(f"入力データがありません: {DATA_DIR}")
    output_dir = make_run_output_dir(run_at)

    print(f"読み込み完了: {list(products.keys())}")

    df = build_ingredient_table(products)
    normalized_df = build_normalized_product_table(products)
    summary = product_weight_summary(df, products)
    jaccard_df = compute_jaccard_matrix(products)
    layers = layer_by_commonality(products)

    print_ingredient_table(df, products)
    print_weight_summary(summary)

    print("\n" + "=" * 80)
    print("【Jaccard類似度（全成分ベース）】")
    print(jaccard_df.round(3).to_string())

    plot_weight_breakdown(df, products, output_dir)
    plot_category_heatmap(df, products, output_dir)
    plot_active_ratio(df, products, output_dir)
    plot_jaccard(jaccard_df, output_dir)

    export_dataframe(df, output_dir / "ingredients_classified.csv", "分類CSV")
    export_dataframe(normalized_df, output_dir / "normalized_ingredients.csv", "正規化成分CSV")
    export_summary(summary, output_dir)
    export_jaccard_matrix(jaccard_df, output_dir)
    export_layers(layers, output_dir)
    export_run_metadata(products, output_dir, run_at)
    print(f"出力ディレクトリ → {output_dir}")


if __name__ == "__main__":
    main()
