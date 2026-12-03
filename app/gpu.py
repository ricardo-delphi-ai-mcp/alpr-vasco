"""Suporte a GPU (CUDA) no ONNX Runtime.

O pacote ``onnxruntime-gpu`` instalado pelo pip não encontra sozinho as DLLs
do CUDA/cuDNN que vêm nos pacotes ``nvidia-*`` (elas ficam dentro de
``site-packages/nvidia``). No Windows é preciso registrar essas pastas no
carregador de DLLs antes de criar a sessão de inferência.

Quando não há GPU/CUDA disponível, tudo continua funcionando no CPU.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

CUDA = "CUDAExecutionProvider"
CPU = "CPUExecutionProvider"

_registered = False
_providers: list[str] | None = None
_dll_handles: list[object] = []


def _site_packages() -> Path | None:
    spec = importlib.util.find_spec("onnxruntime")
    if spec is None or spec.origin is None:
        return None
    return Path(spec.origin).resolve().parent.parent


def register_dlls() -> None:
    """Registra as pastas das DLLs CUDA/cuDNN (somente Windows)."""
    global _registered
    if _registered:
        return
    _registered = True
    if sys.platform != "win32" or not hasattr(os, "add_dll_directory"):
        return

    root = _site_packages()
    if root is None:
        return

    for folder in sorted((root / "nvidia").rglob("*")):
        if folder.is_dir() and any(folder.glob("*.dll")):
            try:
                # O handle precisa ficar vivo; se for coletado, a pasta sai do path.
                _dll_handles.append(os.add_dll_directory(str(folder)))
            except OSError:
                pass
            os.environ["PATH"] = str(folder) + os.pathsep + os.environ.get("PATH", "")


def providers() -> list[str]:
    """Lista de execution providers: CUDA primeiro, CPU como reserva."""
    global _providers
    if _providers is not None:
        return _providers

    register_dlls()
    try:
        import onnxruntime as ort

        available = ort.get_available_providers()
    except Exception:  # noqa: BLE001
        available = []

    _providers = [CUDA, CPU] if CUDA in available else [CPU]
    return _providers


def using_gpu() -> bool:
    return CUDA in providers()


def device_label() -> str:
    """Nome curto do dispositivo para exibir em logs/status."""
    return "GPU (CUDA)" if using_gpu() else "CPU"
