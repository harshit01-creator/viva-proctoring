"""Runtime configuration endpoints for malpractice monitor and offline STT models."""

from __future__ import annotations

import os

from fastapi import APIRouter, Depends

from app.auth import require_instructor
from app.monitor import MonitorConfig, load_monitor_config, save_monitor_config
from app.report import effective_warn_at, load_report_config
from app.schemas import RiskConfigOut
from app.stt import SttConfig, load_stt_config, save_stt_config

router = APIRouter(tags=["config"])


@router.get("/risk/config", response_model=RiskConfigOut)
def get_risk_config() -> RiskConfigOut:
    """Return max_violations, warn_at, frame interval, and server-side strict_mode state."""
    cfg = load_report_config()
    mon_cfg = load_monitor_config()
    dev_mode = os.environ.get("VIVA_DEV_MODE", "").strip() == "1"
    return RiskConfigOut(
        max_violations=int(cfg.max_violations),
        warn_at=effective_warn_at(cfg),
        frame_interval_ms=int(mon_cfg.frame_interval_ms),
        strict_mode=not dev_mode,
    )


@router.get("/monitor/config", response_model=MonitorConfig, dependencies=[Depends(require_instructor)])
def get_monitor_config() -> MonitorConfig:
    """Return the active malpractice monitor thresholds from data/monitor_config.json."""
    return load_monitor_config()


@router.put("/monitor/config", response_model=MonitorConfig, dependencies=[Depends(require_instructor)])
def update_monitor_config(payload: MonitorConfig) -> MonitorConfig:
    """Validate and save updated monitor thresholds to data/monitor_config.json."""
    return save_monitor_config(payload)


@router.get("/stt/config", response_model=SttConfig, dependencies=[Depends(require_instructor)])
def get_stt_config() -> SttConfig:
    """Return the active faster-whisper model configuration."""
    return load_stt_config()


@router.put("/stt/config", response_model=SttConfig, dependencies=[Depends(require_instructor)])
def update_stt_config(payload: SttConfig) -> SttConfig:
    """Validate and persist updated faster-whisper model settings (base/small int8)."""
    return save_stt_config(payload)
