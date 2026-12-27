"""訓練到部署的管線：該跳過的要跳過，改了什麼就只重做後面受影響的步驟。"""
from types import SimpleNamespace

import pytest

from deploy import pipeline
from evaluation.eval_claims import compare

ALL = len(pipeline.STEPS)


@pytest.fixture
def factory(tmp_path, monkeypatch):
    """假的專案：每個檔案只有一行字，步驟不真的執行，只記下叫了哪些。"""
    for step in pipeline.STEPS:
        for name in step.files:
            (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / name).write_text("原本的內容", encoding="utf8")
    monkeypatch.setattr(pipeline, "ROOT", tmp_path)
    monkeypatch.setattr(pipeline, "RUNTIME", tmp_path / "runtime")
    called = []
    run = lambda version="v8", **more: called.clear() or pipeline.run(version, call=lambda args, **k: called.append(args[2]), **more) and list(called)
    return SimpleNamespace(root=tmp_path, run=run)


def test_second_run_does_nothing(factory):
    assert len(factory.run()) == ALL and factory.run() == []


def test_changing_a_rule_does_not_retrain(factory):
    factory.run("v8")
    (factory.root / "newsbrief/judge.py").write_text("改了一條規則", encoding="utf8")
    assert factory.run("v9") == ["evaluation.eval_claims", "newsbrief.release", "evaluation.gate"]


def test_changing_the_lessons_redoes_everything(factory):
    factory.run("v8")
    (factory.root / "evaluation/claim_data.py").write_text("換了教材", encoding="utf8")
    assert len(factory.run("v9")) == ALL


def test_going_back_reuses_the_old_result(factory):
    factory.run("v8")
    path = factory.root / "evaluation/claim_data.py"
    path.write_text("換了教材", encoding="utf8"), factory.run("v9"), path.write_text("原本的內容", encoding="utf8")
    assert factory.run("v10") == ["newsbrief.release", "evaluation.gate"]        # 改回原樣，上次訓練好的還能用


def test_failed_step_stops_and_can_resume(factory):
    def broken(args, **more):
        if args[2] == "evaluation.gate":
            raise RuntimeError("關卡沒過")
    with pytest.raises(RuntimeError):
        pipeline.run("v8", call=broken)
    assert factory.run("v8") == ["evaluation.gate"]                              # 只從失敗的那一步接著做


def test_used_version_name_is_refused_before_training(factory):
    (factory.root / "runtime/releases/v8").mkdir(parents=True)
    with pytest.raises(SystemExit, match="換一個名稱"):
        factory.run("v8")
    assert len(factory.run("v9")) == ALL


def test_dry_run_touches_nothing(factory):
    assert factory.run(dry=True) == [] and not (factory.root / "runtime").exists()


def test_cloud_step_table_can_be_read_on_any_system():
    """步驟表曾經被 Windows 存成 Big5，自己的電腦看不出問題，雲端會讀不懂。只用英文字元，哪裡都一樣。"""
    text = (pipeline.ROOT / "deploy/vertex-pipeline.yaml").read_text(encoding="ascii")
    assert all(f"exec-{step.name}:" in text for step in pipeline.STEPS)


def test_challenger_must_not_be_worse():
    score = lambda right, wrong: dict(正式=dict(正確率=right, 錯誤支持率=wrong))
    compare(score(.92, 0), score(.93, 0))                                        # 少一題，屬於正常的跳動
    for worse in (score(.95, .02), score(.88, 0)):                               # 開始亂背書，或整體退步太多
        with pytest.raises(SystemExit, match="比現任版本差"):
            compare(worse, score(.93, 0))
