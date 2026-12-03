"""词库快照与命中回执。

业务口径：
- 一次意图预测只读取一个一致性快照，撤回、调权等不同批次的变动不会混进同一次打分；
- 只有「已确认」关键词参与意图打分，草稿/待确认/已撤回记录一律排除；
- 同一份词库记录（同类别 + 同关键词）重复导入在一次打分中只计一次权重；
- 关键词权重必须落在管理员在阈值配置中设定的 [keyword_weight_min, keyword_weight_max] 内；
- 快照带内容版本号，预测回执冻结当次实际生效的记录 id、登记编号与权重，
  之后调权或撤回只产生新版本，不改变已落库预测携带的回执。
"""
from __future__ import annotations

from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import json
import re
from typing import Any

from app.store import store

CONFIRMED = "已确认"
ENABLED = "已启用"

WEIGHT_MIN_PARAM = "keyword_weight_min"
WEIGHT_MAX_PARAM = "keyword_weight_max"
DEFAULT_WEIGHT_MIN = 0.1
DEFAULT_WEIGHT_MAX = 5.0

# 关键词加权通道在最终类别得分中的占比，其余来自 TF-IDF 邻近样本通道。
KEYWORD_BLEND = 0.3


def tokenize(text: str) -> Counter:
    """中文按 bigram 切词，英文按单词切词。"""
    chunks = re.findall(r"[㐀-鿿]+|[a-z0-9]+", (text or "").lower())
    tokens: Counter = Counter()
    for chunk in chunks:
        if chunk.isascii() or len(chunk) == 1:
            tokens[chunk] += 1
        else:
            for i in range(len(chunk) - 1):
                tokens[chunk[i : i + 2]] += 1
    return tokens


def _read_snapshot_rows() -> dict[str, list[dict[str, Any]]]:
    """在同一个只读事务里读取打分所需模块，保证一次预测看到的是同一批次的状态。"""
    with closing(store.connect()) as db:
        db.execute("BEGIN")
        try:
            data = {
                module: store.read(db, module)
                for module in ("category", "keyword_lib", "threshold")
            }
        finally:
            db.rollback()
    return data


def _effective_threshold(rows: list[dict[str, Any]], name: str, default: float) -> float:
    for row in rows:
        if row.get("参数名称") == name and row.get("status") == CONFIRMED:
            try:
                return float(row.get("当前阈值"))
            except (ValueError, TypeError):
                continue
    return default


def build_keyword_snapshot() -> dict[str, Any]:
    """构建当前生效词库快照：去重、校验权重范围、计算内容版本号。"""
    data = _read_snapshot_rows()
    weight_min = _effective_threshold(data["threshold"], WEIGHT_MIN_PARAM, DEFAULT_WEIGHT_MIN)
    weight_max = _effective_threshold(data["threshold"], WEIGHT_MAX_PARAM, DEFAULT_WEIGHT_MAX)
    if weight_min > weight_max:
        weight_min, weight_max = weight_max, weight_min

    enabled_categories = {
        str(row.get("类别名称", "")).strip()
        for row in data["category"]
        if row.get("status") == CONFIRMED and row.get("启用状态") == ENABLED
    }

    entries: dict[tuple[str, str], dict[str, Any]] = {}
    excluded: list[dict[str, Any]] = []
    for row in data["keyword_lib"]:
        if row.get("status") != CONFIRMED:
            # 草稿、待确认、已撤回都不进入快照，自然不能参与意图打分。
            continue
        category = str(row.get("所属类别") or "").strip()
        keyword = str(row.get("关键词") or "").strip()
        if not category or not keyword:
            continue
        try:
            weight = float(row.get("匹配权重"))
        except (ValueError, TypeError):
            weight = None
        if weight is None or not (weight_min <= weight <= weight_max):
            excluded.append({
                "keyword_id": row.get("id"),
                "登记编号": row.get("登记编号", ""),
                "关键词": keyword,
                "所属类别": category,
                "匹配权重": row.get("匹配权重"),
                "原因": f"匹配权重超出管理员设定的评分范围[{weight_min}, {weight_max}]，本次预测不参与打分",
            })
            continue
        key = (category, keyword)
        if key in entries:
            # 同文同类的重复导入只保留一份权重，额外记录挂到回执里便于核对。
            entries[key]["duplicate_ids"].append(row.get("id"))
            continue
        entries[key] = {
            "keyword_id": row.get("id"),
            "登记编号": row.get("登记编号", ""),
            "category": category,
            "keyword": keyword,
            "weight": weight,
            "tokens": dict(tokenize(keyword)),
            "启用类别": category in enabled_categories,
            "duplicate_ids": [],
        }

    ordered = sorted(
        entries.values(),
        key=lambda item: (str(item["category"]), str(item["keyword"]), int(item["keyword_id"])),
    )
    digest_payload = [
        [item["category"], item["keyword"], item["weight"], item["keyword_id"]]
        for item in ordered
    ]
    digest = hashlib.md5(
        json.dumps(
            {"entries": digest_payload, "min": weight_min, "max": weight_max},
            ensure_ascii=False,
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()[:10]
    return {
        "version": f"KW-SNAP-{digest}",
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "weight_min": weight_min,
        "weight_max": weight_max,
        "entries": ordered,
        "excluded": excluded,
    }


def score_keyword_channel(text: str, snapshot: dict[str, Any]) -> dict[str, Any]:
    """按快照对咨询文本做加权关键词匹配，返回类别通道分和逐笔命中明细。"""
    query = tokenize(text)
    hits: list[dict[str, Any]] = []
    raw_totals: Counter = Counter()
    for entry in snapshot["entries"]:
        overlap = sum(
            min(count, query.get(term, 0))
            for term, count in entry["tokens"].items()
        )
        if overlap <= 0:
            continue
        participating = bool(entry["启用类别"])
        hit = {
            "keyword_id": entry["keyword_id"],
            "登记编号": entry["登记编号"],
            "关键词": entry["keyword"],
            "所属类别": entry["category"],
            "匹配权重": entry["weight"],
            "命中词项": sorted(term for term in entry["tokens"] if term in query),
            "参与打分": participating,
            "重复导入记录": list(entry["duplicate_ids"]),
            "实际参与权重": round(entry["weight"] * overlap, 4),
        }
        hits.append(hit)
        if participating:
            raw_totals[entry["category"]] += entry["weight"] * overlap

    max_total = max(raw_totals.values(), default=0.0)
    channel_scores = {
        category: round(total / max_total, 6) if max_total else 0.0
        for category, total in raw_totals.items()
    }
    return {"channel": channel_scores, "hits": hits}


def weight_bounds() -> tuple[float, float]:
    """读取管理员设定的词条权重评分范围（供登记/调权校验复用同一口径）。"""
    rows = _read_snapshot_rows()["threshold"]
    weight_min = _effective_threshold(rows, WEIGHT_MIN_PARAM, DEFAULT_WEIGHT_MIN)
    weight_max = _effective_threshold(rows, WEIGHT_MAX_PARAM, DEFAULT_WEIGHT_MAX)
    if weight_min > weight_max:
        weight_min, weight_max = weight_max, weight_min
    return weight_min, weight_max
