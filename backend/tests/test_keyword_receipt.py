"""词库快照、加权命中回执与权重口径的领域测试。"""
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest


@pytest.fixture(autouse=True)
def isolated_store():
    with tempfile.NamedTemporaryFile(suffix=".sqlite3", delete=False) as tf:
        db_path = tf.name
    os.environ["WORKBENCH_DB"] = db_path
    for mod in [k for k in list(sys.modules) if k.startswith("app")]:
        del sys.modules[mod]
    yield
    try:
        os.unlink(db_path)
    except OSError:
        pass


def _seed(module: str, **fields):
    from app.store import store
    with store.edit(module):
        rows = store.rows(module)
        nid = max((int(r.get("id", 0)) for r in rows), default=0) + 1
        entry = {"id": nid, "pending": False, "abnormal": False}
        entry.update(fields)
        rows.append(entry)
    return nid


def _category(name, keywords="订单异常"):
    _seed("category", 类别名称=name, 关键词集=keywords, 优先级="1", 启用状态="已启用",
          status="已确认", 登记编号=f"CATE-{name}", 负责人="t", 生效版本="v1", 备注说明="")


def _keyword(text, category, weight, status="已确认", code=None):
    return _seed(
        "keyword_lib", 关键词=text, 所属类别=category, 匹配权重=str(weight),
        status=status, 登记编号=code or f"KW-{text}-{category}-{weight}",
        添加日期="2026-12-01", 负责人="t", 生效版本="v1", 备注说明="",
    )


def _threshold(name, value):
    _seed("threshold", 参数名称=name, 当前阈值=str(value), status="已确认",
          生效时间="2026-12-01", 调整原因="test", 登记编号=f"TH-{name}",
          负责人="t", 生效版本="v1", 备注说明="")


def _loose_thresholds():
    _threshold("min_confidence", 0.01)
    _threshold("confidence_margin", 0.0)


class TestWeightedKeywordChannel:

    def test_shared_keyword_weight_differentiates_topics(self):
        """退款与未到账都命中「订单异常」时，权重高的类别胜出，回执保留两边明细。"""
        from app.services.intent_predict import IntentPredictService
        _category("支付退款")
        _category("到账咨询")
        _keyword("订单异常", "支付退款", 2.0, code="KW-REF")
        _keyword("订单异常", "到账咨询", 1.0, code="KW-ARR")
        _loose_thresholds()

        result = IntentPredictService().predict_intent("订单异常")
        assert result["预测分类"] == "支付退款"

        receipt = result["词库命中回执"]
        hit_categories = {hit["所属类别"] for hit in receipt["命中明细"]}
        assert hit_categories == {"支付退款", "到账咨询"}
        weights = receipt["类别实际参与权重"]
        # 「订单异常」对该文本有 3 个 bigram 命中，实际参与权重 = 配置权重 × 命中词项数。
        assert weights["支付退款"]["参与权重合计"] == 6.0
        assert weights["到账咨询"]["参与权重合计"] == 3.0
        # 归一化后权重高的类别通道分更高，主导最终转交。
        assert receipt["类别关键词通道分"]["支付退款"] == 1.0
        assert receipt["类别关键词通道分"]["到账咨询"] == 0.5
        assert receipt["最后转交主题"] == "支付退款"
        # 客服能逐笔看到是哪条词库记录影响了归类。
        refs = {hit["登记编号"] for hit in receipt["实际参与命中"]}
        assert {"KW-REF", "KW-ARR"} <= refs

    def test_draft_keyword_never_scores(self):
        """草稿关键词不能参与意图打分。"""
        from app.services.intent_predict import IntentPredictService
        _category("支付退款", keywords="退款")
        _keyword("专属草稿词汇", "支付退款", 5.0, status="草稿", code="KW-DRAFT")
        _loose_thresholds()

        result = IntentPredictService().predict_intent("这里出现专属草稿词汇")
        receipt = result["词库命中回执"]
        assert all(hit["登记编号"] != "KW-DRAFT" for hit in receipt["命中明细"])

    def test_duplicate_import_counts_once(self):
        """同文同类的重复导入只计一次权重，第二笔挂到重复导入记录。"""
        from app.services.intent_predict import IntentPredictService
        _category("支付退款")
        first = _keyword("订单异常", "支付退款", 1.0, code="KW-FIRST")
        second = _keyword("订单异常", "支付退款", 3.0, code="KW-SECOND")
        _loose_thresholds()

        result = IntentPredictService().predict_intent("订单异常")
        receipt = result["词库命中回执"]
        active = receipt["实际参与命中"]
        assert len(active) == 1
        assert active[0]["keyword_id"] == first
        assert active[0]["匹配权重"] == 1.0
        assert second in active[0]["重复导入记录"]
        # 归一化后单类别通道分仍是 1.0，没有被第二笔权重抬高。
        assert receipt["类别关键词通道分"]["支付退款"] == 1.0

    def test_duplicate_creation_rejected(self):
        """服务层直接拒绝同文词条的重复登记。"""
        from app.services.keyword_lib import KeywordLibService
        _category("支付退款")
        _keyword("重复词条", "支付退款", 1.0, code="KW-DUP1")
        entry, errors = KeywordLibService().create_entry({
            "关键词": "重复词条", "所属类别": "支付退款", "匹配权重": "2.0",
        })
        assert entry is None
        assert any("重复导入只能增加一次匹配权重" in msg for msg in errors)

    def test_out_of_range_weight_excluded_and_reported(self):
        """越界权重的已确认记录不参与打分，并在回执剔除记录中说明来历。"""
        from app.services.intent_predict import IntentPredictService
        _category("支付退款")
        _threshold("keyword_weight_min", 0.5)
        _threshold("keyword_weight_max", 3.0)
        _keyword("越界词", "支付退款", 9.0, code="KW-BAD")
        _loose_thresholds()

        result = IntentPredictService().predict_intent("越界词出现了")
        receipt = result["词库命中回执"]
        excluded_codes = {row["登记编号"] for row in receipt["剔除记录"]}
        assert "KW-BAD" in excluded_codes
        assert all(hit["登记编号"] != "KW-BAD" for hit in receipt["命中明细"])


class TestWeightAdjustmentAndSnapshot:

    def test_weight_must_stay_in_admin_range(self):
        from app.services.keyword_lib import KeywordLibService
        _category("支付退款")
        kw_id = _keyword("可调权词", "支付退款", 1.0, code="KW-ADJ")
        _threshold("keyword_weight_min", 0.5)
        _threshold("keyword_weight_max", 3.0)

        svc = KeywordLibService()
        entry, message = svc.adjust_weight(kw_id, 9.0, "越界调权")
        assert entry is None and "评分范围" in message
        entry, message = svc.adjust_weight(kw_id, 2.5, "正常调权")
        assert entry is not None and entry["匹配权重"] == "2.5"
        assert entry["权重调整记录"][-1]["新权重"] == 2.5

    def test_adjust_and_withdraw_batches_never_mix(self):
        """第二次预测看到的是调权+撤回后的新快照，第一次回执保持冻结。"""
        from app.services.intent_predict import IntentPredictService
        from app.services.keyword_lib import KeywordLibService
        _category("支付退款")
        first = _keyword("订单异常", "支付退款", 1.0, code="KW-A")
        second = _keyword("订单异常", "支付退款", 3.0, code="KW-B")
        _loose_thresholds()

        svc = IntentPredictService()
        before = svc.predict_intent("订单异常")
        assert before["词库命中回执"]["实际参与命中"][0]["匹配权重"] == 1.0
        old_version = before["词库快照版本"]

        # 运营调高第一笔权重，同时撤回之前导入的同文第二笔。
        entry, msg = KeywordLibService().adjust_weight(first, 2.8, "提高退款权重")
        assert entry is not None
        KeywordLibService().run_action(second, "撤回记录")

        after = svc.predict_intent("订单异常")
        assert after["词库快照版本"] != old_version
        active = after["词库命中回执"]["实际参与命中"]
        assert len(active) == 1
        assert active[0]["keyword_id"] == first
        assert active[0]["匹配权重"] == 2.8
        # 撤回的同文记录没有混进新回执。
        assert all(hit["keyword_id"] != second for hit in after["词库命中回执"]["命中明细"])
        # 已完成的第一次预测保留实际分流时的权重来历。
        assert before["词库命中回执"]["实际参与命中"][0]["匹配权重"] == 1.0

    def test_completed_prediction_keeps_frozen_receipt(self):
        """调权后新预测换版本，已落库预测仍携带旧权重回执。"""
        from app.services.inquiry import InquiryService
        from app.services.keyword_lib import KeywordLibService
        from app.store import store
        _category("支付退款")
        kw_id = _keyword("订单异常", "支付退款", 1.0, code="KW-FREEZE")
        _loose_thresholds()

        InquiryService().create_entry({
            "用户编号": "USR-1", "咨询内容": "订单异常怎么办",
            "咨询渠道": "在线客服", "负责人": "测试员",
        })
        stored = [
            row for row in store.rows("intent_predict")
            if row.get("原始咨询") == "订单异常怎么办"
        ][-1]
        old_receipt = stored["词库命中回执"]
        assert old_receipt["实际参与命中"][0]["匹配权重"] == 1.0

        KeywordLibService().adjust_weight(kw_id, 2.0, "调权")
        stored_after = store.find("intent_predict", stored["id"])
        assert stored_after["词库命中回执"]["实际参与命中"][0]["匹配权重"] == 1.0
        assert stored_after["词库快照版本"] == old_receipt["词库快照版本"]


class TestBatchImport:

    def test_batch_import_persists_and_skips_same_text(self):
        """批量导入跨模块落库；撞到已存在的同文词条时跳过，不重复增加权重。"""
        from app.services.batch_load import BatchLoadService
        from app.store import store
        _threshold("keyword_weight_min", 0.1)
        _threshold("keyword_weight_max", 5.0)
        # 预置命名序列首条同文记录，本批次扫描到 1 时撞车跳过，再用 2、3、4 补足名额。
        _keyword("导入关键词_1", "通用咨询", 1.0, code="KW-PRE-1")

        svc = BatchLoadService()
        batch, missing = svc.create_entry({
            "数据来源": "关键词CSV导入", "导入数量": "3", "导入日期": "2026-12-03",
        })
        assert not missing
        updated, msg = svc.run_action(batch["id"], "确认导入")
        assert updated["status"] == "已确认"
        # 第 1 条撞同文被跳过且权重不重复增加，另补 3 条全新词条。
        assert updated["校验结果"] == "通过3条，重复跳过1条，异常0条"
        same_text = [
            row for row in store.rows("keyword_lib")
            if row.get("关键词") == "导入关键词_1"
        ]
        assert len(same_text) == 1
        assert same_text[0]["登记编号"] == "KW-PRE-1"
        assert all(row.get("导入批次") for row in store.rows("keyword_lib")
                   if str(row.get("导入批次", "")).startswith("BATC"))


class TestLabelIndependenceAndReview:

    def test_label_sample_survives_keyword_withdrawal(self):
        """词库撤回不影响同文独立人工标注的样本资格。"""
        from app.services.intent_predict import IntentPredictService
        from app.services.label_tool import LabelToolService
        _category("播放体验", keywords="播放")
        kw_id = _keyword("独立标注专属文本", "播放体验", 2.0, code="KW-LINK")
        _seed("label_tool", 原始文本="独立标注专属文本", 标注类别="播放体验", 标注人员="标注员",
              标注日期="2026-12-01", status="已确认", 登记编号="LABE-1",
              负责人="t", 生效版本="v1", 备注说明="")
        _loose_thresholds()

        from app.services.keyword_lib import KeywordLibService
        KeywordLibService().run_action(kw_id, "撤回记录")

        dataset = LabelToolService().get_training_dataset()
        assert any(item["text"] == "独立标注专属文本" for item in dataset)
        result = IntentPredictService().predict_intent("独立标注专属文本")
        assert "播放体验" in result["预测分类"]
        assert result["词库命中回执"]["命中明细"] == []

    def test_review_follows_same_receipt_and_records_conclusion(self):
        """人工复核沿同一份词库命中回执维持或修正。"""
        from app.services.human_review import HumanReviewService
        from app.services.inquiry import InquiryService
        from app.store import store
        _category("支付退款")
        _keyword("订单异常", "支付退款", 2.0, code="KW-REV")
        _loose_thresholds()

        InquiryService().create_entry({
            "用户编号": "USR-2", "咨询内容": "订单异常退款",
            "咨询渠道": "在线客服", "负责人": "测试员",
        })
        pred = [
            row for row in store.rows("intent_predict")
            if row.get("原始咨询") == "订单异常退款"
        ][-1]

        # 人工复核任务直接沿用预测冻结的同一份词库命中回执。
        with store.edit("human_review"):
            review_rows = store.rows("human_review")
            rev_id = max((int(row.get("id", 0)) for row in review_rows), default=0) + 1
            review_rows.append({
                "id": rev_id,
                "原预测分类": pred["预测分类"],
                "人工判定": pred["预测分类"],
                "修正原因": "核对词库命中回执",
                "复核人": "复核员",
                "关联预测编号": pred["登记编号"],
                "词库命中回执": pred["词库命中回执"],
                "登记编号": f"HUMA-{rev_id:04d}",
                "负责人": "测试员",
                "生效版本": "v1.0",
                "备注说明": "",
                "status": "草稿",
                "pending": True,
                "abnormal": False,
            })
        review = store.find("human_review", rev_id)
        assert review["词库命中回执"]["回执编号"] == pred["词库命中回执"]["回执编号"]

        updated, _ = HumanReviewService().run_action(rev_id, "提交复核")
        assert updated["复核结论"] == "维持原归类"

        with store.edit("human_review"):
            review2 = store.find("human_review", rev_id)
            review2["人工判定"] = "到账咨询"
        updated, _ = HumanReviewService().run_action(rev_id, "提交复核")
        assert updated["复核结论"] == "修正归类"
