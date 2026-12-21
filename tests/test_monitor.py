"""Tests for Module 2: live malpractice monitor (YOLOv8n + MediaPipe) and /frame endpoint."""

from collections.abc import Generator
from pathlib import Path
from unittest.mock import patch

import cv2
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.database import Base, get_db
from app.main import create_app
from app.models import Incident
from app.monitor import (
    MonitorConfig,
    process_frame,
    process_frame_with_details,
    reset_session_state,
)
from tests.conftest import login_instructor, seed_fixture_question_bank, start_assigned_session

ASSETS_DIR = Path("tests/fixtures/assets")


@pytest.fixture()
def monitor_db(tmp_path: Path) -> Generator[tuple[sessionmaker, MonitorConfig], None, None]:
    """Provide an isolated SQLite session factory and temp incidents directory."""
    reset_session_state()
    db_file = tmp_path / "test_monitor.db"
    engine = create_engine(
        f"sqlite:///{db_file.as_posix()}",
        connect_args={"check_same_thread": False},
    )
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    import app.models  # noqa: F401

    Base.metadata.create_all(bind=engine)
    cfg = MonitorConfig(incidents_dir=str(tmp_path / "incidents"))
    yield TestingSessionLocal, cfg
    reset_session_state()


def test_monitor_assets_flags_and_latency(
    monitor_db: tuple[sessionmaker, MonitorConfig],
) -> None:
    """Assert normal, multiple_faces, no_face (>3s), and cell_phone (2x) flags + print latency."""
    SessionMaker, cfg = monitor_db
    latencies: list[float] = []

    normal_img = cv2.imread(str(ASSETS_DIR / "normal_face.jpg"))
    two_faces_img = cv2.imread(str(ASSETS_DIR / "two_faces.jpg"))
    no_face_img = cv2.imread(str(ASSETS_DIR / "no_face.jpg"))
    phone_img = cv2.imread(str(ASSETS_DIR / "phone.jpg"))
    assert normal_img is not None
    assert two_faces_img is not None
    assert no_face_img is not None
    assert phone_img is not None

    db = SessionMaker()
    try:
        # Warm up YOLO + FaceLandmarker once before measuring per-frame latencies.
        process_frame_with_details("warmup-sess", normal_img, timestamp_s=0.0, db=db, config=cfg)
        reset_session_state("warmup-sess")

        # 1. Normal face -> 0 flags
        flags_normal, det_normal = process_frame_with_details(
            "sess-normal", normal_img, timestamp_s=0.0, db=db, config=cfg
        )
        latencies.append(det_normal["latency_ms"])
        assert flags_normal == []

        # 2. Two faces -> multiple_faces flag immediately + saved frame + DB row
        flags_multi, det_multi = process_frame_with_details(
            "sess-multi", two_faces_img, timestamp_s=0.0, db=db, config=cfg
        )
        latencies.append(det_multi["latency_ms"])
        assert [f["type"] for f in flags_multi] == ["multiple_faces"]
        assert Path(flags_multi[0]["frame_path"]).is_file()

        # 3. No face -> absent <=3s ok, absent >3s triggers no_face
        flags_absent_1, det_abs_1 = process_frame_with_details(
            "sess-absent", no_face_img, timestamp_s=0.0, db=db, config=cfg
        )
        latencies.append(det_abs_1["latency_ms"])
        assert flags_absent_1 == []

        flags_absent_2, det_abs_2 = process_frame_with_details(
            "sess-absent", no_face_img, timestamp_s=3.5, db=db, config=cfg
        )
        latencies.append(det_abs_2["latency_ms"])
        assert [f["type"] for f in flags_absent_2] == ["no_face"]

        # 4. Phone -> 1st detection does not flag; 2nd consecutive detection flags cell_phone
        flags_phone_1, det_p1 = process_frame_with_details(
            "sess-phone", phone_img, timestamp_s=0.0, db=db, config=cfg
        )
        latencies.append(det_p1["latency_ms"])
        assert "cell_phone" not in [f["type"] for f in flags_phone_1]

        flags_phone_2, det_p2 = process_frame_with_details(
            "sess-phone", phone_img, timestamp_s=0.5, db=db, config=cfg
        )
        latencies.append(det_p2["latency_ms"])
        assert "cell_phone" in [f["type"] for f in flags_phone_2]

        stored_rows = db.query(Incident).all()
        stored_types = {row.type for row in stored_rows}
        assert {"multiple_faces", "no_face", "cell_phone"}.issubset(stored_types)
        for row in stored_rows:
            assert row.latency_ms is not None and row.latency_ms > 0.0
            assert row.frame_path and Path(row.frame_path).is_file()
    finally:
        db.close()

    avg_ms = sum(latencies) / len(latencies)
    max_ms = max(latencies)
    print(f"\n=== Monitor Per-Frame Latency ({len(latencies)} frames) ===")
    print(f"Average latency: {avg_ms:.2f} ms | Max latency: {max_ms:.2f} ms")


def test_monitor_gaze_away_threshold_over_3_seconds(
    monitor_db: tuple[sessionmaker, MonitorConfig],
) -> None:
    """gaze_away flags only when head yaw exceeds threshold for > 3 seconds."""
    SessionMaker, cfg = monitor_db
    normal_img = cv2.imread(str(ASSETS_DIR / "normal_face.jpg"))
    assert normal_img is not None

    db = SessionMaker()
    try:
        with patch("app.monitor._detect_objects", return_value=[]), patch(
            "app.monitor._detect_faces_and_yaw",
            return_value={"face_count": 1, "face_boxes": [[10, 10, 100, 100]], "yaw_degrees": 40.0},
        ):
            first = process_frame("sess-gaze", normal_img, timestamp_s=10.0, db=db, config=cfg)
            second = process_frame("sess-gaze", normal_img, timestamp_s=12.5, db=db, config=cfg)
            third = process_frame("sess-gaze", normal_img, timestamp_s=13.5, db=db, config=cfg)

        assert first == []
        assert second == []
        assert len(third) == 1
        assert third[0]["type"] == "gaze_away"
        assert third[0]["confidence"] > 0.0
    finally:
        db.close()


@pytest.fixture()
def monitor_client(
    tmp_path: Path,
) -> Generator[tuple[TestClient, MonitorConfig], None, None]:
    """Isolated TestClient wired to temporary DB and monitor config."""
    reset_session_state()
    db_file = tmp_path / "test_monitor_api.db"
    engine = create_engine(
        f"sqlite:///{db_file.as_posix()}",
        connect_args={"check_same_thread": False},
    )
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    import app.models  # noqa: F401

    Base.metadata.create_all(bind=engine)
    def override_get_db() -> Generator[Session, None, None]:
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    with TestingSessionLocal() as db:
        seed_fixture_question_bank(db)

    cfg = MonitorConfig(incidents_dir=str(tmp_path / "incidents"))
    test_app = create_app()
    test_app.dependency_overrides[get_db] = override_get_db
    with TestClient(test_app) as client:
        login_instructor(client)
        yield client, cfg
    reset_session_state()


def test_post_session_frame_endpoint_logs_incident(
    monitor_client: tuple[TestClient, MonitorConfig],
) -> None:
    """POST /session/{id}/frame analyzes uploaded image and logs Incident in report."""
    client, cfg = monitor_client
    started = start_assigned_session(client, "stu-mon-1", "dbms")
    session_id = started["session_id"]

    two_faces_bytes = (ASSETS_DIR / "two_faces.jpg").read_bytes()
    with patch("app.routers.session.load_monitor_config", return_value=cfg):
        frame_resp = client.post(
            f"/session/{session_id}/frame",
            headers={"X-Session-Token": started["session_token"]},
            files={"frame": ("two_faces.jpg", two_faces_bytes, "image/jpeg")},
        )

    assert frame_resp.status_code == 200
    body = frame_resp.json()
    assert body["session_id"] == session_id
    assert body["latency_ms"] > 0.0
    assert [f["type"] for f in body["flags"]] == ["multiple_faces"]

    report = client.get(f"/session/{session_id}/report").json()
    assert len(report["incidents"]) == 1
    assert report["incidents"][0]["type"] == "multiple_faces"
    assert report["incidents"][0]["latency_ms"] == body["latency_ms"]


def test_debug_telemetry_per_class_and_multi_confirm(
    monitor_client: tuple[TestClient, MonitorConfig],
) -> None:
    """POST /frame returns debug telemetry, tags below-threshold boxes grey, and honors confirm frames."""
    client, base_cfg = monitor_client
    cfg = base_cfg.model_copy(
        update={
            "yolo_class_conf": {"cell phone": 0.99, "laptop": 0.45, "book": 0.45},
            "yolo_debug_min_conf": 0.15,
            "multiple_faces_confirm_frames": 2,
        }
    )
    started_dbg = start_assigned_session(client, "stu-dbg-1", "dbms")
    session_id = started_dbg["session_id"]
    dbg_hdr = {"X-Session-Token": started_dbg["session_token"]}

    phone_bytes = (ASSETS_DIR / "phone.jpg").read_bytes()
    two_faces_bytes = (ASSETS_DIR / "two_faces.jpg").read_bytes()

    with patch("app.routers.session.load_monitor_config", return_value=cfg):
        p_resp = client.post(
            f"/session/{session_id}/frame",
            headers=dbg_hdr,
            data={"jpeg_quality": "0.88"},
            files={"frame": ("phone.jpg", phone_bytes, "image/jpeg")},
        )
        assert p_resp.status_code == 200
        p_body = p_resp.json()
        assert p_body["flags"] == []
        dbg = p_body["debug"]
        assert dbg is not None
        assert dbg["jpeg_quality"] == 0.88
        assert dbg["frame_width"] > 0 and dbg["frame_height"] > 0
        # Phone confidence is < 0.99 so it appears as below-threshold debug box (above_threshold=False).
        phone_boxes = [d for d in dbg["yolo_detections"] if d["label"] == "cell phone"]
        assert len(phone_boxes) >= 1
        assert all(d["above_threshold"] is False for d in phone_boxes)

        # multiple_faces_confirm_frames=2: 1st frame does not flag, 2nd frame flags.
        mf1 = client.post(
            f"/session/{session_id}/frame",
            headers=dbg_hdr,
            files={"frame": ("mf1.jpg", two_faces_bytes, "image/jpeg")},
        ).json()
        assert "multiple_faces" not in [f["type"] for f in mf1["flags"]]

        mf2 = client.post(
            f"/session/{session_id}/frame",
            headers=dbg_hdr,
            files={"frame": ("mf2.jpg", two_faces_bytes, "image/jpeg")},
        ).json()
        assert "multiple_faces" in [f["type"] for f in mf2["flags"]]


def test_live_monitor_and_stt_config_endpoints(
    monitor_client: tuple[TestClient, MonitorConfig],
    tmp_path: Path,
) -> None:
    """GET/PUT /monitor/config and /stt/config validate and persist settings."""
    client, _ = monitor_client
    mon_file = tmp_path / "monitor_config.json"
    stt_file = tmp_path / "stt_config.json"

    from app.monitor import load_monitor_config as real_load_mon, save_monitor_config as real_save_mon
    from app.stt import load_stt_config as real_load_stt, save_stt_config as real_save_stt

    with (
        patch("app.routers.config_routes.load_monitor_config", side_effect=lambda: real_load_mon(mon_file)),
        patch("app.routers.config_routes.save_monitor_config", side_effect=lambda c: real_save_mon(c, mon_file)),
        patch("app.routers.config_routes.load_stt_config", side_effect=lambda: real_load_stt(stt_file)),
        patch("app.routers.config_routes.save_stt_config", side_effect=lambda c: real_save_stt(c, stt_file)),
    ):
        g_mon = client.get("/monitor/config")
        assert g_mon.status_code == 200
        payload = g_mon.json()
        payload["yolo_imgsz"] = 640
        payload["yolo_class_conf"]["cell phone"] = 0.30
        payload["multiple_faces_confirm_frames"] = 2

        p_mon = client.put("/monitor/config", json=payload)
        assert p_mon.status_code == 200
        assert p_mon.json()["yolo_imgsz"] == 640
        assert p_mon.json()["yolo_class_conf"]["cell phone"] == 0.30
        assert real_load_mon(mon_file).yolo_imgsz == 640

        p_stt = client.put("/stt/config", json={"model_size": "small", "compute_type": "int8", "device": "cpu"})
        assert p_stt.status_code == 200
        assert p_stt.json()["model_size"] == "small"
        assert real_load_stt(stt_file).model_size == "small"


def test_calibrate_presets_and_evaluation_smoke(tmp_path: Path) -> None:
    """scripts/calibrate.py builds A/B/C/D presets and evaluates scenarios cleanly."""
    import json as json_lib
    import shutil
    from scripts.calibrate import build_presets, evaluate_presets

    base = MonitorConfig(yolo_imgsz=480)
    presets = dict((k, cfg) for k, _, cfg in build_presets(base))
    assert presets["B"].yolo_imgsz == 640
    assert presets["B"].yolo_class_conf["cell phone"] == 0.30
    assert presets["C"].yolo_model_path.endswith("yolov8s.pt")
    assert presets["D"].gaze_yaw_threshold_degrees == 20.0

    # Minimal replay set using normal + phone + second_person assets (testing A vs B without yolov8s download).
    cal_dir = tmp_path / "cal"
    for scen, src, count in [
        ("normal_1", "normal_face.jpg", 2),
        ("phone", "phone.jpg", 2),
        ("second_person", "two_faces.jpg", 2),
    ]:
        sdir = cal_dir / scen
        sdir.mkdir(parents=True)
        frames = []
        for idx in range(count):
            fname = f"frame_{idx:04d}.jpg"
            shutil.copyfile(ASSETS_DIR / src, sdir / fname)
            frames.append({"file": fname, "timestamp_s": idx * 0.5})
        (sdir / "meta.json").write_text(json_lib.dumps({"frames": frames}), encoding="utf-8")

    with patch("scripts.calibrate.build_presets", return_value=[("A", "test A", base), ("B", "test B", presets["B"])]):
        res_list, rec = evaluate_presets(cal_dir, base)
    assert len(res_list) == 2
    assert all(r.false_alarms == 0 for r in res_list)
    assert rec is not None


@pytest.mark.parametrize(
    ("frame_id", "boxes"),
    [
        ("v2_normal2_frame04", [[517, 276, 677, 460], [520, 287, 704, 501]]),
        ("v2_normal2_frame07", [[513, 279, 673, 473], [520, 330, 710, 547]]),
        ("v2_normal2_frame09", [[508, 282, 671, 475], [519, 307, 711, 523]]),
        ("v2_normal2_frame10", [[507, 282, 669, 477], [515, 297, 691, 513]]),
    ],
)
def test_mediapipe_duplicate_face_boxes_deduplicated(
    frame_id: str,
    boxes: list[list[int]],
) -> None:
    """Overlapping MediaPipe duplicate boxes from v2/normal_2 frames collapse to 1 face."""
    from app.monitor import _deduplicate_face_boxes

    deduped = _deduplicate_face_boxes(boxes, iou_threshold=0.50, iomin_threshold=0.65)
    assert len(deduped) == 1, f"{frame_id} failed deduplication: {deduped}"


def test_distinct_face_boxes_remain_two() -> None:
    """Clearly separate face bounding boxes remain distinct (count == 2)."""
    from app.monitor import _deduplicate_face_boxes

    separate_boxes = [[120, 140, 260, 310], [520, 180, 680, 360]]
    deduped = _deduplicate_face_boxes(separate_boxes, iou_threshold=0.50, iomin_threshold=0.65)
    assert len(deduped) == 2


def test_calibrate_objects_scenario_set() -> None:
    """scripts/calibrate.py exposes the 9-scenario objects calibration set."""
    from scripts.calibrate import OBJECT_SCENARIOS, SCENARIO_SETS

    names = [name for name, _, _ in OBJECT_SCENARIOS]
    assert names == [
        "phone_held",
        "phone_ear",
        "phone_desk",
        "phone_lap",
        "notebook_closed",
        "notebook_open",
        "book_open",
        "normal_1",
        "normal_2",
    ]
    assert SCENARIO_SETS["objects"] == OBJECT_SCENARIOS


def test_phone_face_overlap_guard_suppresses_hand_on_cheek() -> None:
    """Face-overlapping cell_phone boxes need conf>=0.60 and hRatio>=0.35 while side/high-conf pass."""
    from app.monitor import _apply_phone_face_overlap_guard

    cfg = MonitorConfig(
        phone_face_overlap_conf=0.60,
        phone_face_min_height_ratio=0.35,
        phone_face_overlap_threshold=0.30,
        phone_face_expand_ratio=0.15,
    )
    face_boxes = [[473, 272, 625, 464]]  # height = 192
    dets = [
        # v3/normal_1 frame 16 hand-on-cheek (conf=0.51 < 0.60) -> suppressed
        {"label": "cell phone", "confidence": 0.5068, "bbox": [562, 370, 624, 464], "threshold": 0.30, "above_threshold": True},
        # small thumb fragment inside face (hRatio = 50/192 = 0.26 < 0.35, even if conf >= 0.60) -> suppressed
        {"label": "cell phone", "confidence": 0.64, "bbox": [480, 410, 530, 460], "threshold": 0.30, "above_threshold": True},
        # genuine held phone near lower face (conf=0.70 >= 0.60, h=117/192=0.61 >= 0.35) -> kept
        {"label": "cell phone", "confidence": 0.6994, "bbox": [472, 386, 620, 503], "threshold": 0.30, "above_threshold": True},
        # side-of-ear phone outside face region -> keeps 0.30 threshold
        {"label": "cell phone", "confidence": 0.55, "bbox": [350, 240, 460, 400], "threshold": 0.30, "above_threshold": True},
    ]
    _apply_phone_face_overlap_guard(dets, face_boxes, cfg)
    assert [d["above_threshold"] for d in dets] == [False, False, True, True]


def test_lower_half_upscale_merges_detections() -> None:
    """lower_half_upscale_2x runs a second YOLO pass on bottom half and merges boxes cleanly."""
    from unittest.mock import MagicMock
    import numpy as np

    cfg = MonitorConfig(lower_half_upscale_2x=True, target_objects=["book"], yolo_class_conf={"book": 0.25})
    frame = np.zeros((480, 640, 3), dtype="uint8")

    # Full-frame returns nothing; lower-half 2x crop finds book at [200, 100, 400, 300] -> [100, 290, 200, 390]
    box_mock = MagicMock()
    box_mock.cls = [73]
    box_mock.conf = [0.40]
    box_mock.xyxy = [MagicMock(tolist=lambda: [200.0, 100.0, 400.0, 300.0])]
    res_empty = []
    res_low = [MagicMock(boxes=[box_mock])]
    model_mock = MagicMock()
    model_mock.names = {73: "book"}
    model_mock.predict.side_effect = [res_empty, res_low]

    from app.monitor import _detect_objects

    with patch("app.monitor._get_yolo_model", return_value=model_mock):
        dets = _detect_objects(frame, cfg, include_below_threshold=False)
    assert len(dets) == 1
    assert dets[0]["label"] == "book"
    assert dets[0]["bbox"] == [100, 290, 200, 390]
    assert dets[0]["above_threshold"] is True


def test_gaze_baseline_smoothing_hysteresis_and_pitch_guard(
    monitor_db: tuple[sessionmaker, MonitorConfig],
) -> None:
    """Off-center baseline, 5-frame median, hysteresis (th-5), and pitch-down reading are handled cleanly."""
    SessionMaker, cfg = monitor_db
    cfg = cfg.model_copy(
        update={
            "gaze_yaw_threshold_degrees": 20.0,
            "gaze_hysteresis_degrees": 5.0,
            "gaze_baseline_seconds": 3.0,
            "gaze_away_seconds": 3.0,
        }
    )
    normal_img = cv2.imread(str(ASSETS_DIR / "normal_face.jpg"))
    assert normal_img is not None
    db = SessionMaker()
    try:
        # 1. Off-center camera (~+15 deg neutral yaw): student faces screen at +15 deg during 3s baseline,
        # then looks +28 deg (only +13 deg relative to baseline < 20 deg) -> must NOT flag gaze_away.
        with patch("app.monitor._detect_objects", return_value=[]):
            with patch(
                "app.monitor._detect_faces_and_yaw",
                side_effect=[
                    {"face_count": 1, "face_boxes": [[10, 10, 100, 100]], "yaw_degrees": 15.0, "pitch_degrees": 5.0},
                    {"face_count": 1, "face_boxes": [[10, 10, 100, 100]], "yaw_degrees": 16.0, "pitch_degrees": 5.0},
                    {"face_count": 1, "face_boxes": [[10, 10, 100, 100]], "yaw_degrees": 14.0, "pitch_degrees": 5.0},
                    {"face_count": 1, "face_boxes": [[10, 10, 100, 100]], "yaw_degrees": 28.0, "pitch_degrees": 5.0},
                    {"face_count": 1, "face_boxes": [[10, 10, 100, 100]], "yaw_degrees": 28.0, "pitch_degrees": 5.0},
                    {"face_count": 1, "face_boxes": [[10, 10, 100, 100]], "yaw_degrees": 28.0, "pitch_degrees": 5.0},
                ],
            ):
                for ts in (0.0, 1.0, 2.0, 3.2, 5.0, 7.0):
                    assert process_frame("sess-offcenter", normal_img, timestamp_s=ts, db=db, config=cfg) == []

        # 2. Pitch-down (reading/typing at -18 deg pitch with 23 deg yaw) -> suppressed.
        with patch("app.monitor._detect_objects", return_value=[]):
            with patch(
                "app.monitor._detect_faces_and_yaw",
                side_effect=[
                    {"face_count": 1, "face_boxes": [[10, 10, 100, 100]], "yaw_degrees": 0.0, "pitch_degrees": 2.0},
                    {"face_count": 1, "face_boxes": [[10, 10, 100, 100]], "yaw_degrees": 0.0, "pitch_degrees": 2.0},
                    {"face_count": 1, "face_boxes": [[10, 10, 100, 100]], "yaw_degrees": 23.0, "pitch_degrees": -18.0},
                    {"face_count": 1, "face_boxes": [[10, 10, 100, 100]], "yaw_degrees": 23.0, "pitch_degrees": -18.0},
                    {"face_count": 1, "face_boxes": [[10, 10, 100, 100]], "yaw_degrees": 23.0, "pitch_degrees": -18.0},
                ],
            ):
                for ts in (0.0, 1.5, 3.1, 4.8, 6.5):
                    assert process_frame("sess-pitchdown", normal_img, timestamp_s=ts, db=db, config=cfg) == []

        # 3. Hysteresis: enter above 20 deg, stay flagged at 17 deg (>= 15), clear below 15 deg.
        with patch("app.monitor._detect_objects", return_value=[]):
            with patch(
                "app.monitor._detect_faces_and_yaw",
                side_effect=[
                    {"face_count": 1, "face_boxes": [[10, 10, 100, 100]], "yaw_degrees": 0.0, "pitch_degrees": 0.0},
                    {"face_count": 1, "face_boxes": [[10, 10, 100, 100]], "yaw_degrees": 0.0, "pitch_degrees": 0.0},
                    {"face_count": 1, "face_boxes": [[10, 10, 100, 100]], "yaw_degrees": 25.0, "pitch_degrees": 0.0},
                    {"face_count": 1, "face_boxes": [[10, 10, 100, 100]], "yaw_degrees": 25.0, "pitch_degrees": 0.0},
                    {"face_count": 1, "face_boxes": [[10, 10, 100, 100]], "yaw_degrees": 17.0, "pitch_degrees": 0.0},
                    {"face_count": 1, "face_boxes": [[10, 10, 100, 100]], "yaw_degrees": 17.0, "pitch_degrees": 0.0},
                    {"face_count": 1, "face_boxes": [[10, 10, 100, 100]], "yaw_degrees": 17.0, "pitch_degrees": 0.0},
                    {"face_count": 1, "face_boxes": [[10, 10, 100, 100]], "yaw_degrees": 10.0, "pitch_degrees": 0.0},
                    {"face_count": 1, "face_boxes": [[10, 10, 100, 100]], "yaw_degrees": 10.0, "pitch_degrees": 0.0},
                    {"face_count": 1, "face_boxes": [[10, 10, 100, 100]], "yaw_degrees": 10.0, "pitch_degrees": 0.0},
                ],
            ):
                assert process_frame("sess-hyst", normal_img, timestamp_s=0.0, db=db, config=cfg) == []
                assert process_frame("sess-hyst", normal_img, timestamp_s=2.0, db=db, config=cfg) == []
                assert process_frame("sess-hyst", normal_img, timestamp_s=3.1, db=db, config=cfg) == []
                assert process_frame("sess-hyst", normal_img, timestamp_s=4.5, db=db, config=cfg) == []
                # Drops to 17.0 (still above leave threshold 15.0, smoothed median >= 17.0) and reaches 3s at t=6.2
                process_frame("sess-hyst", normal_img, timestamp_s=5.2, db=db, config=cfg)
                process_frame("sess-hyst", normal_img, timestamp_s=5.8, db=db, config=cfg)
                flagged = process_frame("sess-hyst", normal_img, timestamp_s=6.3, db=db, config=cfg)
                assert [f["type"] for f in flagged] == ["gaze_away"]
                # Single 10.0 frame keeps median at 17.0; 3 consecutive 10.0 frames push median < 15.0 and clear.
                assert [f["type"] for f in process_frame("sess-hyst", normal_img, timestamp_s=6.8, db=db, config=cfg)] == ["gaze_away"]
                process_frame("sess-hyst", normal_img, timestamp_s=7.2, db=db, config=cfg)
                assert process_frame("sess-hyst", normal_img, timestamp_s=7.6, db=db, config=cfg) == []
    finally:
        db.close()


def test_two_of_three_object_window(
    monitor_db: tuple[sessionmaker, MonitorConfig],
) -> None:
    """Object flag triggers on 2 detections within the last 3 frames (Hit -> Miss -> Hit)."""
    SessionMaker, cfg = monitor_db
    cfg = cfg.model_copy(update={"consecutive_object_detections": 2, "object_window_size": 3})
    normal_img = cv2.imread(str(ASSETS_DIR / "normal_face.jpg"))
    assert normal_img is not None
    phone_det = [{"label": "cell phone", "confidence": 0.72, "bbox": [10, 10, 80, 120], "threshold": 0.30, "above_threshold": True}]
    db = SessionMaker()
    try:
        with patch(
            "app.monitor._detect_faces_and_yaw",
            return_value={"face_count": 1, "face_boxes": [[200, 100, 350, 250]], "yaw_degrees": 0.0, "pitch_degrees": 0.0},
        ), patch("app.monitor._detect_objects", side_effect=[phone_det, [], phone_det]):
            assert process_frame("sess-2of3", normal_img, timestamp_s=0.0, db=db, config=cfg) == []
            assert process_frame("sess-2of3", normal_img, timestamp_s=0.3, db=db, config=cfg) == []
            third = process_frame("sess-2of3", normal_img, timestamp_s=0.6, db=db, config=cfg)
            assert [f["type"] for f in third] == ["cell_phone"]
    finally:
        db.close()


def test_lower_half_upscale_skipped_when_phone_like_found_on_first_pass() -> None:
    """Skip expensive lower-half 2x pass when full-frame YOLO finds phone/remote >= 0.15."""
    from unittest.mock import MagicMock
    import numpy as np
    from app.monitor import _detect_objects

    cfg = MonitorConfig(lower_half_upscale_2x=True, target_objects=["cell phone"], yolo_class_conf={"cell phone": 0.30})
    frame = np.zeros((480, 640, 3), dtype="uint8")

    box_mock = MagicMock()
    box_mock.cls = [67]
    box_mock.conf = [0.22]
    box_mock.xyxy = [MagicMock(tolist=lambda: [100.0, 100.0, 180.0, 220.0])]
    res_first = [MagicMock(boxes=[box_mock])]
    model_mock = MagicMock()
    model_mock.names = {67: "cell phone"}
    model_mock.predict.return_value = res_first

    with patch("app.monitor._get_yolo_model", return_value=model_mock):
        dets = _detect_objects(frame, cfg, include_below_threshold=True)

    assert model_mock.predict.call_count == 1
    assert len(dets) == 1
    assert dets[0]["label"] == "cell phone"
