"""意图预测领域服务：TF-IDF 邻近样本 + 已确认关键词加权双通道打分。

关键口径：
- 关键词加权与 TF-IDF 样本打分共用同一份词库快照，撤回/调权不会跨批次混入同一次预测；
- 草稿关键词不参与打分；同文同类词库记录去重后只计一次权重；越界权重被剔除并登记在回执；
- 每次预测落库「词库命中回执」与「词库快照版本」，冻结实际参与的记录 id、登记编号、
  实际参与权重与最后转交主题，之后词库调权/撤回只影响新版本生效后的预测；
- 两个类别同口径命中时，回执同时保留两边明细，最终转交主题按加权总分取第一并写明依据。
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from math import log, sqrt
from typing import Any

from app.services.base import BaseModuleService
from app.services.keyword_snapshot import (
    KEYWORD_BLEND,
    build_keyword_snapshot,
    score_keyword_channel,
    tokenize as _tokenize,
)
from app.store import store


def _tfidf_vector(counts: Counter, doc_count: int, freq: Counter) -> dict[str, float]:
    return {
        t: (1 + log(n)) * (1 + log((1 + doc_count) / (1 + freq[t])))
        for t, n in counts.items()
    }


def _cosine_sim(a: dict[str, float], b: dict[str, float]) -> float:
    dot = sum(v * b.get(t, 0) for t, v in a.items())
    na = sqrt(sum(v * v for v in a.values()))
    nb = sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0


def _get_threshold(param_name: str, default: float) -> float:
    """从阈值配置模块读取配置值，未配置时使用默认值。"""
    for row in store.rows("threshold"):
        if row.get("参数名称") == param_name and row.get("status") == "已确认":
            try:
                return float(row.get("当前阈值", default))
            except (ValueError, TypeError):
                return default
    return default


class IntentPredictService(BaseModuleService):
    MODULE = "intent_predict"
    ENTITY = "预测结果"
    OPERATION_TERM = "确认预测"
    ACTION_HOLD = None
    LIST_FIELDS = [
        "原始咨询", "预测分类", "置信度分数", "预测时间", "词库快照版本", "词库命中回执",
        "登记编号", "负责人", "生效版本", "备注说明",
    ]
    REQUIRED_FIELDS = ["原始咨询", "预测分类", "置信度分数"]
    STATUS_ORDER = ["草稿", "待确认", "已确认", "已撤回"]
    ACTION_RULES = {"确认预测": "已确认", "提交确认": "待确认", "撤回记录": "已撤回"}
    NEGATIVE_ACTIONS = ["撤回记录"]

    def _empty_result(self, text: str, reason: str) -> dict[str, Any]:
        snapshot = build_keyword_snapshot()
        receipt = self._build_receipt(
            text=text, snapshot=snapshot, hits=[], category_weight={},
            blended={}, tfidf_scores={}, keyword_scores={},
            best_label=None, review=True, empty_reason=reason,
        )
        return {
            "预测分类": None, "置信度分数": 0.0, "参考样本": None, "需人工复核": True,
            "词库快照版本": snapshot["version"], "词库命中回执": receipt,
        }

    def predict_intent(self, text: str) -> dict[str, Any]:
        """双通道打分：TF-IDF 邻近样本分 + 已确认关键词加权分，返回命中回执。"""
        text = text.strip()
        if len(text) < 2:
            return self._empty_result(text, "咨询文本不足两个字符")

        categories = [
            row for row in store.rows("category")
            if row.get("status") == "已确认" and row.get("启用状态") == "已启用"
        ]
        if not categories:
            return self._empty_result(text, "没有已启用的意图类别")

        # 一次预测只读一个词库快照：调权与撤回的不同批次状态不会被拼进同一次打分。
        snapshot = build_keyword_snapshot()
        keyword_outcome = score_keyword_channel(text, snapshot)
        keyword_scores: dict[str, float] = keyword_outcome["channel"]
        hits = keyword_outcome["hits"]

        # 训练样本仅来自类别内置关键词集、已确认标注和复核回流；
        # 词库关键词走独立加权通道，避免同文记录重复累计匹配权重。
        examples: list[tuple[str, str]] = []
        cat_keywords: dict[str, list[str]] = {}
        for cat in categories:
            cat_name = cat.get("类别名称", "")
            cat_keywords.setdefault(cat_name, [])
            kw_set_raw = cat.get("关键词集", "")
            if kw_set_raw:
                cat_keywords[cat_name].extend(
                    [kw.strip() for kw in kw_set_raw.split(",") if kw.strip()]
                )
        for cat_name, kw_list in cat_keywords.items():
            for kw_text in dict.fromkeys(kw_list):
                examples.append((cat_name, kw_text))

        for row in store.rows("label_tool"):
            # 独立人工标注的样本资格只取决于标注自身状态，词库撤回不影响其参与。
            if row.get("status") == "已确认":
                label = row.get("标注类别")
                raw_text = row.get("原始文本")
                if label and raw_text:
                    examples.append((label, raw_text))

        for row in store.rows("human_review"):
            if row.get("status") == "已确认":
                corrected = row.get("人工判定")
                original_pred = row.get("原预测分类")
                reason = row.get("修正原因", "")
                if corrected and original_pred != corrected:
                    examples.append((corrected, reason))

        if not examples and not keyword_scores:
            return self._empty_result(text, "没有可用的训练样本或已确认关键词")

        # ---- TF-IDF 通道 ----
        documents = [_tokenize(sample) for _, sample in examples] if examples else []
        freq = Counter()
        for doc in documents:
            freq.update(doc)
        doc_count = len(documents)

        tfidf_scores: dict[str, float] = {}
        best_sample: dict[str, str] = {}
        if documents:
            query_vec = _tfidf_vector(_tokenize(text), doc_count, freq)
            doc_vecs = [_tfidf_vector(doc, doc_count, freq) for doc in documents]
            sim_map: dict[str, tuple[float, str]] = {}
            for (label, sample), vec in zip(examples, doc_vecs):
                sim = _cosine_sim(query_vec, vec)
                if label not in sim_map or sim > sim_map[label][0]:
                    sim_map[label] = (sim, sample)
            max_sim = max((v[0] for v in sim_map.values()), default=0.0) or 1.0
            for label, (sim, sample) in sim_map.items():
                tfidf_scores[label] = round(sim / max_sim, 6)
                best_sample[label] = sample

        # ---- 双通道融合：关键词通道按管理员权重区分相近主题 ----
        # 两个通道都为 0 的类别（如已停用类别的历史标注）不参与排名，避免噪声进入回执。
        labels = {
            label
            for label in set(tfidf_scores) | set(keyword_scores)
            if tfidf_scores.get(label, 0.0) > 0.0 or keyword_scores.get(label, 0.0) > 0.0
        }
        blended: dict[str, float] = {}
        for label in labels:
            kw = keyword_scores.get(label, 0.0)
            tf = tfidf_scores.get(label, 0.0)
            blended[label] = round((1 - KEYWORD_BLEND) * tf + KEYWORD_BLEND * kw, 6)

        ranked = sorted(labels, key=lambda lbl: (-blended[lbl], lbl))
        if not ranked:
            return self._empty_result(text, "没有任何类别产生得分")

        best_label = ranked[0]
        best_score = blended[best_label]
        runner_up_label = ranked[1] if len(ranked) > 1 else None
        runner_up_score = blended[runner_up_label] if runner_up_label else 0.0

        min_conf = _get_threshold("min_confidence", 0.15)
        margin = _get_threshold("confidence_margin", 0.05)
        certain = best_score >= min_conf and best_score - runner_up_score >= margin

        category_weight = self._category_participation(hits)
        receipt = self._build_receipt(
            text=text, snapshot=snapshot, hits=hits, category_weight=category_weight,
            blended=blended, tfidf_scores=tfidf_scores,
            keyword_scores=keyword_scores, best_label=best_label,
            review=not certain, best_sample=best_sample.get(best_label),
            runner_up_label=runner_up_label, runner_up_score=runner_up_score,
            certain=certain,
        )

        return {
            "预测分类": best_label if certain else f"{best_label}(低置信度)",
            "置信度分数": round(best_score, 4),
            "参考样本": best_sample.get(best_label),
            "需人工复核": not certain,
            "备选分类": runner_up_label,
            "备选分数": round(runner_up_score, 4) if runner_up_label else 0.0,
            "词库快照版本": snapshot["version"],
            "词库命中回执": receipt,
        }

    @staticmethod
    def _category_participation(hits: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        """汇总每个类别实际参与打分的权重与命中笔数（排除未启用类别的命中不参与）。"""
        summary: dict[str, dict[str, Any]] = {}
        for hit in hits:
            category = hit["所属类别"]
            bucket = summary.setdefault(category, {"参与权重合计": 0.0, "命中笔数": 0, "记录": []})
            if hit["参与打分"]:
                bucket["参与权重合计"] = round(
                    bucket["参与权重合计"] + hit["实际参与权重"], 4)
                bucket["命中笔数"] += 1
                bucket["记录"].append(hit["登记编号"])
        return summary

    def _build_receipt(
        self,
        *,
        text: str,
        snapshot: dict[str, Any],
        hits: list[dict[str, Any]],
        category_weight: dict[str, dict[str, Any]],
        blended: dict[str, float],
        tfidf_scores: dict[str, float],
        keyword_scores: dict[str, float],
        best_label: str | None,
        review: bool,
        empty_reason: str = "",
        best_sample: str | None = None,
        runner_up_label: str | None = None,
        runner_up_score: float = 0.0,
        certain: bool = False,
    ) -> dict[str, Any]:
        """构建词库命中回执：客服可沿登记编号逐笔核对是哪条词库记录影响了归类。"""
        participating_hits = [hit for hit in hits if hit["参与打分"]]
        return {
            "回执编号": (
                f"RECP-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}"
                f"-{snapshot['version'].split('-')[-1]}"
            ),
            "预测时间": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
            "原始咨询": text,
            "词库快照版本": snapshot["version"],
            "权重评分范围": {"下限": snapshot["weight_min"], "上限": snapshot["weight_max"]},
            "命中明细": hits,
            "实际参与命中": [
                {
                    "登记编号": hit["登记编号"],
                    "keyword_id": hit["keyword_id"],
                    "关键词": hit["关键词"],
                    "所属类别": hit["所属类别"],
                    "匹配权重": hit["匹配权重"],
                    "实际参与权重": hit["实际参与权重"],
                    "重复导入记录": hit["重复导入记录"],
                }
                for hit in participating_hits
            ],
            "类别实际参与权重": category_weight,
            "类别关键词通道分": keyword_scores,
            "类别邻近样本分": tfidf_scores,
            "类别融合总分": blended,
            "最后转交主题": best_label,
            "转交判定": (
                "确定转交" if certain else "低置信度转人工复核"
            ) if best_label else empty_reason or "无可用主题",
            "参考样本": best_sample,
            "备选主题": runner_up_label,
            "备选融合总分": round(runner_up_score, 4),
            "剔除记录": snapshot["excluded"],
            "需人工复核": review,
        }

    def get_prediction_receipt(self, prediction_id: int) -> dict[str, Any] | None:
        """读取某笔预测冻结的词库命中回执，供人工复核沿同一回执维持或修正。"""
        entry = store.find(self.MODULE, prediction_id)
        if entry is None:
            return None
        return {
            "prediction_id": prediction_id,
            "登记编号": entry.get("登记编号"),
            "预测分类": entry.get("预测分类"),
            "置信度分数": entry.get("置信度分数"),
            "词库快照版本": entry.get("词库快照版本"),
            "词库命中回执": entry.get("词库命中回执"),
        }

    def compute_model_stats(self) -> dict[str, Any]:
        """基于已确认的预测结果和人工复核计算模型统计数据。"""
        predictions = [
            row for row in store.rows(self.MODULE)
            if row.get("status") == "已确认"
        ]
        reviews = [
            row for row in store.rows("human_review")
            if row.get("status") == "已确认"
        ]

        total = len(predictions)
        reviewed = len(reviews)
        correct = sum(
            1 for pred in predictions
            if any(
                rev.get("登记编号") == pred.get("登记编号") and
                rev.get("原预测分类") == rev.get("人工判定")
                for rev in reviews
            )
        )

        return {
            "total_predictions": total,
            "reviewed_count": reviewed,
            "correct_count": correct,
            "accuracy": round(correct / total, 4) if total else 0.0,
            "review_ratio": round(reviewed / total, 4) if total else 0.0,
        }
