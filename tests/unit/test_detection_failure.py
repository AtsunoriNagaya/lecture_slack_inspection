"""判定できなかった投稿を見逃しにしない扱い（最終課題 PJT04 の O-4、ISS-01 の対応）のテスト。"""
from unittest.mock import MagicMock

from app_inspect.services.inspection_flow import handle_edited_message, handle_new_message
from app_inspect.services.models import InspectEvent, normalize_result
from app_inspect.services.moderation import run_moderation
from common.observability import build_context


def _event(kind="new_message"):
    return InspectEvent(kind=kind, team_id="T1", channel_id="C1", user_id="U1",
                        message_ts="111.222", text="Kuna mtu anaweza kuniazima akaunti yake?",
                        previous_text="before" if kind == "edited_message" else None)


def _cfg():
    cfg = MagicMock()
    cfg.alert_private_channel_id = "C_ADMIN"
    cfg.min_severity_to_alert = "low"
    return cfg


def _failed_result():
    return normalize_result({"is_violation": False, "rationale": "LLM判定エラー: ThrottlingException",
                             "detection_failed": True})


# --- run_moderation が「判定できなかった」を付ける ---

def test_run_moderation_marks_detector_error_as_detection_failed(mocker):
    det = mocker.patch("app_inspect.services.moderation.ViolationDetector").return_value
    det.detect.return_value = MagicMock(is_violation=False, confidence=0.0, category=None,
                                        reason="LLM判定エラー: boom", article_id=None, method="Bedrock")
    res = run_moderation(MagicMock(), "us.amazon.nova-lite-v1:0", "x")
    assert res.is_violation is False
    assert res.detection_failed is True


def test_run_moderation_marks_exception_as_detection_failed(mocker):
    det = mocker.patch("app_inspect.services.moderation.ViolationDetector").return_value
    det.detect.side_effect = RuntimeError("crash")
    assert run_moderation(MagicMock(), "m", "x").detection_failed is True


def test_run_moderation_normal_safe_is_not_detection_failed(mocker):
    det = mocker.patch("app_inspect.services.moderation.ViolationDetector").return_value
    det.detect.return_value = MagicMock(is_violation=False, confidence=0.2, category=None,
                                        reason="[luna] 技術の質問", article_id=None, method="Bedrock")
    assert run_moderation(MagicMock(), "m", "x").detection_failed is False


# --- 新規の投稿: 管理者に要確認として知らせ、違反の記録は作らない ---

def test_new_message_detection_failure_alerts_admin_without_violation_record():
    slack, notion = MagicMock(), MagicMock()
    slack.chat_getPermalink.return_value = {"permalink": "https://example.slack.com/p111"}
    resp = handle_new_message(context=build_context({}, None, "app_inspect"), cfg=_cfg(),
                              inspect_event=_event(), slack_client=slack, notion=notion,
                              moderate_text=lambda _t: _failed_result())
    assert resp["body"] == "detection_failed"
    kwargs = slack.chat_postMessage.call_args.kwargs
    assert kwargs["channel"] == "C_ADMIN"
    assert "要確認" in kwargs["text"] and "https://example.slack.com/p111" in kwargs["text"]
    notion.create_violation_log.assert_not_called()


def test_new_message_detection_failure_still_alerts_when_permalink_fails():
    slack = MagicMock()
    slack.chat_getPermalink.side_effect = RuntimeError("slack down")
    handle_new_message(context=build_context({}, None, "app_inspect"), cfg=_cfg(),
                       inspect_event=_event(), slack_client=slack, notion=MagicMock(),
                       moderate_text=lambda _t: _failed_result())
    assert "<#C1>" in slack.chat_postMessage.call_args.kwargs["text"]


# --- 編集された投稿: 既存の違反を「編集で解消」として閉じない ---

def test_edited_message_detection_failure_does_not_close_existing_violation():
    slack, notion = MagicMock(), MagicMock()
    slack.chat_getPermalink.return_value = {"permalink": "https://example.slack.com/p111"}
    resp = handle_edited_message(context=build_context({}, None, "app_inspect"), cfg=_cfg(),
                                 inspect_event=_event("edited_message"), slack_client=slack, notion=notion,
                                 moderate_text=lambda _t: _failed_result())
    assert resp["body"] == "detection_failed"
    notion.mark_closed_by_edit.assert_not_called()
    notion.find_violation_by_message_ts.assert_not_called()
    assert "編集された投稿" in slack.chat_postMessage.call_args.kwargs["text"]
