"""Use TinyCLIP locally when MobileNet is uncertain about a scene."""

from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F


MODELO = Path(__file__).resolve().parent / "models" / "etiquetas.pt"
# TinyCLIP recognizes landscapes. Darkness, a pose or a sword alone
# cannot establish a defeat, a boss encounter or another game event.
ENTORNOS = frozenset({"agua", "bosque", "cristales", "nieve", "pueblo", "ruinas"})


def _norma(x, pesos, clave):
    return F.layer_norm(x, (256,), pesos[clave + ".weight"], pesos[clave + ".bias"])


def _lineal(x, pesos, clave):
    return F.linear(x, pesos[clave + ".weight"], pesos[clave + ".bias"])


def _transformer(x, pesos, capas, causal=False):
    """TinyCLIP ViT-8M pre-LN blocks. QKV projections are packed during weight preparation."""
    lote, longitud, ancho = x.shape
    for i in range(capas):
        prefijo = f"encoder.layers.{i}."
        z = _norma(x, pesos, prefijo + "layer_norm1")
        qkv = _lineal(z, pesos, prefijo + "self_attn.qkv")
        q, k, v = qkv.view(lote, longitud, 3, 4, 64).permute(2, 0, 3, 1, 4)
        z = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
        z = z.transpose(1, 2).reshape(lote, longitud, ancho)
        x = x + _lineal(z, pesos, prefijo + "self_attn.out_proj")
        z = _norma(x, pesos, prefijo + "layer_norm2")
        z = F.gelu(_lineal(z, pesos, prefijo + "mlp.fc1"))
        x = x + _lineal(z, pesos, prefijo + "mlp.fc2")
    return x


class Etiquetador:
    """Compare two views with descriptions of game scenes and unrelated screens."""

    def __init__(self):
        datos = torch.load(MODELO, map_location="cpu", weights_only=True)
        if datos["version"] != 1:
            raise ValueError("Unsupported version of etiquetas.pt.")
        self.clases = datos["clases"]
        self.textos = datos["textos"].float()
        self.pesos = {k: v.float() for k, v in datos["vision"].items()}
        self.escala = datos["escala"]
        self.media = torch.tensor(datos["media"]).view(1, 3, 1, 1)
        self.desvio = torch.tensor(datos["desvio"]).view(1, 3, 1, 1)

    def _similitudes(self, img):
        h, w = img.shape[:2]
        # The full frame preserves the HUD. The center crop emphasizes the environment.
        lado = int(min(h, w) * 0.9)
        x0, y0 = (w - lado) // 2, (h - lado) // 2
        centro = img[y0:y0 + lado, x0:x0 + lado]
        vistas = np.stack([cv2.resize(v, (224, 224), interpolation=cv2.INTER_AREA)
                           for v in (img, centro)])
        x = torch.from_numpy(vistas).permute(0, 3, 1, 2).flip(1).float()
        x = (x / 255.0 - self.media) / self.desvio
        pesos = self.pesos
        x = F.conv2d(x, pesos["embeddings.patch_embedding.weight"], stride=16)
        parches = x.flatten(2).transpose(1, 2)
        cls = pesos["embeddings.class_embedding"].expand(len(x), 1, -1)
        x = torch.cat((cls, parches), dim=1) + pesos["embeddings.position_embedding.weight"]
        x = _transformer(_norma(x, pesos, "pre_layrnorm"), pesos, capas=10)
        x = _norma(x[:, 0], pesos, "post_layernorm")
        vectores = F.normalize(F.linear(x, pesos["visual_projection.weight"]))
        return vectores @ self.textos.T

    def _consenso(self, similitudes):
        valores, ids = similitudes.topk(2, dim=1)
        clase = self.clases[int(ids[0, 0])]
        # Rank every candidate. If the top class cannot be verified,
        # abstain even if the runner-up is an eligible scene.
        if clase not in ENTORNOS or ids[0, 0] != ids[1, 0]:
            return None, 0.0
        probabilidades = (similitudes * self.escala).softmax(dim=1)
        puntuacion = float(probabilidades[:, ids[0, 0]].min())
        margen = float((valores[:, 0] - valores[:, 1]).min())
        if puntuacion < 0.65 or margen < 0.024 or valores[:, 0].min() < .42:
            return None, puntuacion
        return clase, puntuacion

    @torch.inference_mode()
    def sugerir(self, img_bgr: np.ndarray) -> tuple[str | None, float]:
        """Return a suggestion and its relative score. The score is uncalibrated."""
        if (not isinstance(img_bgr, np.ndarray) or img_bgr.ndim != 3
                or img_bgr.shape[2] != 3 or img_bgr.dtype != np.uint8
                or min(img_bgr.shape[:2]) < 64):
            return None, 0.0
        mini = cv2.resize(img_bgr, (32, 32), interpolation=cv2.INTER_AREA)
        if cv2.cvtColor(mini, cv2.COLOR_BGR2GRAY).std() < 4.0:
            return None, 0.0
        return self._consenso(self._similitudes(img_bgr))
