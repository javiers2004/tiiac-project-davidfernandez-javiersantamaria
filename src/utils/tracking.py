"""Seguimiento de experimentos con Weights & Biases.

Aislado en un modulo para que el resto del codigo no dependa de wandb y para
que los tests puedan correr con modo='disabled'.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

_AVISADO: set[str] = set()


def _avisar_una_vez(mensaje: str) -> None:
    """Imprime un aviso la primera vez. Dentro del bucle se repetiria 256 veces."""
    if mensaje not in _AVISADO:
        _AVISADO.add(mensaje)
        print(mensaje)


def abrir_run(cfg: dict, nombre: str | None = None) -> Any | None:
    """Abre un run de W&B, o devuelve None si esta desactivado.

    Args:
        cfg: la configuracion completa, que se guarda con el run.
        nombre: como se llama el run en la web. Si es None se usa
            experimento.nombre, que es el mismo para todos y hace que una
            lista de veinte runs sea ilegible.
    """
    wcfg = cfg.get("wandb", {})
    if wcfg.get("modo") == "disabled":
        return None
    try:
        import wandb
    except ImportError:
        print("aviso: wandb no esta instalado; se sigue sin registrar")
        return None

    # Sin clave, wandb pregunta por terminal y, si no se tiene cuenta, revienta
    # sin guardar nada. Reproducir una imagen no puede exigir una cuenta de W&B.
    if wcfg.get("modo", "online") == "online" and not wandb.api.api_key:
        print("aviso: sin clave de W&B (WANDB_API_KEY); se sigue sin registrar")
        return None

    # W&B escribe sus runs en una carpeta 'wandb/'. Si la crea en la raiz del
    # repositorio, Python la toma por el paquete 'wandb' (es un paquete de
    # espacio de nombres: no necesita __init__.py) y tapa a la libreria
    # instalada, de modo que `pytest tests/` falla desde la raiz. Se cuelga
    # por eso de un directorio propio.
    destino = Path(wcfg.get("directorio", ".registros"))
    destino.mkdir(parents=True, exist_ok=True)

    return wandb.init(
        project=wcfg.get("proyecto", "tiiac-2026"),
        entity=wcfg.get("entidad"),
        name=nombre or cfg["experimento"]["nombre"],
        config=cfg,
        mode=wcfg.get("modo", "online"),
        dir=str(destino),
    )


def registrar(run: Any | None, metricas: dict, paso: int | None = None) -> None:
    """Registra metricas si hay run abierto. Silencioso si no.

    Un fallo de W&B no puede tumbar la optimizacion. Pasa cuando dos
    optimizaciones se solapan: wandb.init() devuelve el run global que ya
    existe, de modo que las dos comparten objeto y la que termina primero lo
    cierra; la otra revienta en el siguiente log con varios minutos de
    calculo ya hecho. La imagen importa mas que el registro.
    """
    if run is None:
        return
    try:
        run.log(metricas, step=paso)
    except Exception as e:                                   # noqa: BLE001
        _avisar_una_vez(f"aviso: W&B dejo de registrar ({type(e).__name__}); "
                        "la optimizacion sigue")


def registrar_imagen(run: Any | None, clave: str, imagen, paso: int | None = None,
                     titulo: str = "") -> None:
    """Sube una imagen al run, si hay run y si wandb esta disponible.

    `imagen` es un tensor (3,H,W) o (N,3,H,W) en [0,1]. Con varias se suben
    todas, que es lo que hace falta para una interpolacion o un lote diverso.

    Aislado aqui por el mismo motivo que el resto del modulo: el codigo de
    interpretabilidad no debe importar wandb ni saber si esta instalado.
    """
    if run is None:
        return
    try:
        import wandb
    except ImportError:
        return

    lote = imagen if imagen.dim() == 4 else imagen.unsqueeze(0)
    try:
        run.log({clave: [wandb.Image(f, caption=titulo) for f in lote]}, step=paso)
    except Exception as e:                                   # noqa: BLE001
        _avisar_una_vez(f"aviso: W&B dejo de registrar ({type(e).__name__}); "
                        "la optimizacion sigue")
