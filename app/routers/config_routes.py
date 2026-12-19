"""Runtime configuration endpoints for malpractice monitor and offline STT models."""

from __future__ import annotations

from fastapi import APIRouter

from app.monitor import MonitorConfig, load_monitor_config, save_monitor_config
from app.stt import SttConfig, load_stt_config, save_stt_config

router = APIRouter(tags=["config"])


@router.get("/monitor/config", response_model=MonitorConfig)
def get_monitor_config() -> MonitorConfig:
    """Return the active malpractice monitor thresholds from data/monitor_config.json."""
    return load_monitor_config()


@router.put("/monitor/config", response_model=MonitorConfig)
def update_monitor_config(payload: MonitorConfig) -> MonitorConfig:
    """Validate and save updated monitor thresholds to data/monitor_config.json."""
    return save_monitor_config(payload)


@router.get("/stt/config", response_model=SttConfig)
def get_stt_config() -> SttConfig:
    """Return the active faster-whisper model configuration."""
    return load_stt_config()


@router.put("/stt/config", response_model=SttConfig)
def update_stt_config(payload: SttConfig) -> SttConfig:
    """Validate and persist updated faster-whisper model settings (base/small int8)."""
    return save_stt_config(payload)
