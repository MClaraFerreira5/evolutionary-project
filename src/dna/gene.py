from __future__ import annotations

import math
import random
from typing import Sequence
from PIL import ImageDraw


def _clamp_int(val: float, low: int, high: int) -> int:
    return max(low, min(high, int(round(val))))


def _clamp_float(val: float, low: float, high: float) -> float:
    return max(low, min(high, float(val)))


class Gene:
    """Classe base para uma primitiva geométrica (Gene) com cor RGBA."""

    def __init__(
        self,
        width: int,
        height: int,
        color: tuple[int, int, int, int] | None = None,
        active: bool = True,
    ) -> None:
        self.width = int(width)
        self.height = int(height)
        self.color: tuple[int, int, int, int] = (
            tuple(color) if color is not None else self.random_color()
        )
        self.active = bool(active)

    @staticmethod
    def random_color() -> tuple[int, int, int, int]:
        """Gera uma cor RGBA aleatória com transparência equilibrada."""
        return (
            random.randint(0, 255),
            random.randint(0, 255),
            random.randint(0, 255),
            random.randint(20, 180),
        )

    def _mutate_color(self, strength: float = 1.0, medium: bool = False) -> None:
        r, g, b, a = self.color
        sigma = (45.0 if medium else 15.0) * strength
        # Muda apenas 1 canal ou todos suavemente para refinar tons
        if not medium and random.random() < 0.6:
            ch = random.randint(0, 3)
            vals = [r, g, b, a]
            delta = random.gauss(0.0, sigma)
            low, high = (15, 220) if ch == 3 else (0, 255)
            vals[ch] = _clamp_int(vals[ch] + delta, low, high)
            self.color = (vals[0], vals[1], vals[2], vals[3])
        else:
            self.color = (
                _clamp_int(r + random.gauss(0.0, sigma), 0, 255),
                _clamp_int(g + random.gauss(0.0, sigma), 0, 255),
                _clamp_int(b + random.gauss(0.0, sigma), 0, 255),
                _clamp_int(a + random.gauss(0.0, sigma), 15, 220),
            )

    def _mutate_geometry(self, strength: float = 1.0, medium: bool = False) -> None:
        raise NotImplementedError("Subclasses devem implementar _mutate_geometry()")

    def mutate(
        self,
        strength: float = 1.0,
        medium_rate: float = 0.15,
        allow_toggle: bool = True,
    ) -> None:
        """Aplica mutação suave (soft) ou média (medium) na forma, cor ou ativação.

        Args:
            strength: Fator de escala da mutação (1.0 = normal, <1.0 = ajuste fino).
            medium_rate: Probabilidade de aplicar um salto médio em vez de suave.
            allow_toggle: Se False (ex: baseline Berg), mantém `active` fixo sem poda de 3%.
        """
        is_medium = random.random() < medium_rate
        roll = random.random()

        if allow_toggle:
            if roll < 0.55:
                self._mutate_geometry(strength=strength, medium=is_medium)
            elif roll < 0.97:
                self._mutate_color(strength=strength, medium=is_medium)
            else:
                self.active = not self.active
        else:
            if roll < (0.55 / 0.97):
                self._mutate_geometry(strength=strength, medium=is_medium)
            else:
                self._mutate_color(strength=strength, medium=is_medium)

    def draw(self, draw: ImageDraw.ImageDraw) -> None:
        raise NotImplementedError("Subclasses devem implementar draw()")

    def clone(self) -> Gene:
        raise NotImplementedError("Subclasses devem implementar clone()")


class Triangle(Gene):
    """Gene representado por um triângulo de 3 vértices."""

    def __init__(
        self,
        width: int,
        height: int,
        vertices: Sequence[tuple[int, int]] | None = None,
        color: tuple[int, int, int, int] | None = None,
        active: bool = True,
    ) -> None:
        super().__init__(width, height, color=color, active=active)
        if vertices is not None:
            self.vertices: list[tuple[int, int]] = [
                (int(x), int(y)) for x, y in vertices
            ]
        else:
            # Inicializa os 3 vértices em torno de uma região local (evita triângulos gigantes caóticos)
            cx = random.randint(0, self.width)
            cy = random.randint(0, self.height)
            spread_x = max(8, int(self.width * 0.25))
            spread_y = max(8, int(self.height * 0.25))
            self.vertices = [
                (
                    _clamp_int(cx + random.randint(-spread_x, spread_x), 0, self.width),
                    _clamp_int(cy + random.randint(-spread_y, spread_y), 0, self.height),
                )
                for _ in range(3)
            ]

    def _mutate_geometry(self, strength: float = 1.0, medium: bool = False) -> None:
        scale = 0.22 if medium else 0.06
        sigma_x = max(1.5, self.width * scale * strength)
        sigma_y = max(1.5, self.height * scale * strength)

        if not medium and random.random() < 0.75:
            # Move apenas 1 vértice (ajuste fino de contorno)
            idx = random.randint(0, 2)
            vx, vy = self.vertices[idx]
            self.vertices[idx] = (
                _clamp_int(vx + random.gauss(0.0, sigma_x), 0, self.width),
                _clamp_int(vy + random.gauss(0.0, sigma_y), 0, self.height),
            )
        else:
            # Translada o triângulo inteiro ou move todos os vértices
            dx = random.gauss(0.0, sigma_x)
            dy = random.gauss(0.0, sigma_y)
            self.vertices = [
                (
                    _clamp_int(vx + dx, 0, self.width),
                    _clamp_int(vy + dy, 0, self.height),
                )
                for vx, vy in self.vertices
            ]

    def draw(self, draw: ImageDraw.ImageDraw) -> None:
        if self.active:
            draw.polygon(self.vertices, fill=self.color)

    def clone(self) -> Triangle:
        return Triangle(
            self.width,
            self.height,
            vertices=self.vertices.copy(),
            color=self.color,
            active=self.active,
        )


class Circle(Gene):
    """Gene representado por círculo/elipse parametrizado por centro e raios (sem risco de bbox invertida)."""

    def __init__(
        self,
        width: int,
        height: int,
        cx: int | None = None,
        cy: int | None = None,
        rx: int | None = None,
        ry: int | None = None,
        bbox: Sequence[int] | None = None,
        color: tuple[int, int, int, int] | None = None,
        active: bool = True,
    ) -> None:
        super().__init__(width, height, color=color, active=active)
        max_r_x = max(4, int(self.width * 0.35))
        max_r_y = max(4, int(self.height * 0.35))

        if bbox is not None:
            x0, y0, x1, y1 = bbox
            self.cx = _clamp_int((x0 + x1) / 2, 0, self.width)
            self.cy = _clamp_int((y0 + y1) / 2, 0, self.height)
            self.rx = max(1, int(abs(x1 - x0) / 2))
            self.ry = max(1, int(abs(y1 - y0) / 2))
        else:
            self.cx = int(cx) if cx is not None else random.randint(0, self.width)
            self.cy = int(cy) if cy is not None else random.randint(0, self.height)
            if rx is None or ry is None:
                base_r = random.randint(2, max(3, min(max_r_x, max_r_y)))
                self.rx = int(rx) if rx is not None else base_r
                self.ry = int(ry) if ry is not None else base_r
            else:
                self.rx = int(rx)
                self.ry = int(ry)

    @property
    def bbox(self) -> list[int]:
        return [
            self.cx - self.rx,
            self.cy - self.ry,
            self.cx + self.rx,
            self.cy + self.ry,
        ]

    def _mutate_geometry(self, strength: float = 1.0, medium: bool = False) -> None:
        scale = 0.20 if medium else 0.05
        sigma_x = max(1.5, self.width * scale * strength)
        sigma_y = max(1.5, self.height * scale * strength)
        max_rx = max(4, int(self.width * 0.5))
        max_ry = max(4, int(self.height * 0.5))

        if random.random() < 0.55:
            self.cx = _clamp_int(self.cx + random.gauss(0.0, sigma_x), 0, self.width)
            self.cy = _clamp_int(self.cy + random.gauss(0.0, sigma_y), 0, self.height)
        else:
            drx = random.gauss(0.0, sigma_x * 0.7)
            dry = drx if random.random() < 0.5 else random.gauss(0.0, sigma_y * 0.7)
            self.rx = _clamp_int(self.rx + drx, 1, max_rx)
            self.ry = _clamp_int(self.ry + dry, 1, max_ry)

    def draw(self, draw: ImageDraw.ImageDraw) -> None:
        if self.active:
            draw.ellipse(self.bbox, fill=self.color)

    def clone(self) -> Circle:
        return Circle(
            self.width,
            self.height,
            cx=self.cx,
            cy=self.cy,
            rx=self.rx,
            ry=self.ry,
            color=self.color,
            active=self.active,
        )


class Rectangle(Gene):
    """Gene de quadrado/retângulo com suporte a rotação livre para alinhar com bordas inclinadas."""

    def __init__(
        self,
        width: int,
        height: int,
        cx: int | None = None,
        cy: int | None = None,
        half_w: int | None = None,
        half_h: int | None = None,
        angle: float | None = None,
        color: tuple[int, int, int, int] | None = None,
        active: bool = True,
    ) -> None:
        super().__init__(width, height, color=color, active=active)
        max_hw = max(4, int(self.width * 0.30))
        max_hh = max(4, int(self.height * 0.30))

        self.cx = cx if cx is not None else random.randint(0, self.width)
        self.cy = cy if cy is not None else random.randint(0, self.height)
        self.half_w = half_w if half_w is not None else random.randint(2, max_hw)
        self.half_h = half_h if half_h is not None else random.randint(2, max_hh)
        self.angle = angle if angle is not None else random.uniform(0.0, math.pi)

    def _corners(self) -> list[tuple[int, int]]:
        cos_a = math.cos(self.angle)
        sin_a = math.sin(self.angle)
        dx_w, dy_w = self.half_w * cos_a, self.half_w * sin_a
        dx_h, dy_h = -self.half_h * sin_a, self.half_h * cos_a

        return [
            (int(round(self.cx - dx_w - dx_h)), int(round(self.cy - dy_w - dy_h))),
            (int(round(self.cx + dx_w - dx_h)), int(round(self.cy + dy_w - dy_h))),
            (int(round(self.cx + dx_w + dx_h)), int(round(self.cy + dy_w + dy_h))),
            (int(round(self.cx - dx_w + dx_h)), int(round(self.cy - dy_w + dy_h))),
        ]

    def _mutate_geometry(self, strength: float = 1.0, medium: bool = False) -> None:
        scale = 0.20 if medium else 0.05
        sigma_x = max(1.5, self.width * scale * strength)
        sigma_y = max(1.5, self.height * scale * strength)
        max_hw = max(4, int(self.width * 0.5))
        max_hh = max(4, int(self.height * 0.5))

        choice = random.random()
        if choice < 0.45:
            self.cx = _clamp_int(self.cx + random.gauss(0.0, sigma_x), 0, self.width)
            self.cy = _clamp_int(self.cy + random.gauss(0.0, sigma_y), 0, self.height)
        elif choice < 0.80:
            self.half_w = _clamp_int(
                self.half_w + random.gauss(0.0, sigma_x * 0.7), 1, max_hw
            )
            self.half_h = _clamp_int(
                self.half_h + random.gauss(0.0, sigma_y * 0.7), 1, max_hh
            )
        else:
            sigma_ang = (0.5 if medium else 0.15) * strength
            self.angle = (self.angle + random.gauss(0.0, sigma_ang)) % math.pi

    def draw(self, draw: ImageDraw.ImageDraw) -> None:
        if self.active:
            draw.polygon(self._corners(), fill=self.color)

    def clone(self) -> Rectangle:
        return Rectangle(
            self.width,
            self.height,
            cx=self.cx,
            cy=self.cy,
            half_w=self.half_w,
            half_h=self.half_h,
            angle=self.angle,
            color=self.color,
            active=self.active,
        )


class Line(Gene):
    """Gene representado por um segmento de reta com espessura variável."""

    def __init__(
        self,
        width: int,
        height: int,
        thickness: int | None = None,
        p1: tuple[int, int] | None = None,
        p2: tuple[int, int] | None = None,
        color: tuple[int, int, int, int] | None = None,
        active: bool = True,
    ) -> None:
        super().__init__(width, height, color=color, active=active)
        if p1 is not None and p2 is not None:
            self.p1 = (int(p1[0]), int(p1[1]))
            self.p2 = (int(p2[0]), int(p2[1]))
        else:
            x1 = random.randint(0, self.width)
            y1 = random.randint(0, self.height)
            spread_x = max(8, int(self.width * 0.30))
            spread_y = max(8, int(self.height * 0.30))
            self.p1 = (x1, y1)
            self.p2 = (
                _clamp_int(x1 + random.randint(-spread_x, spread_x), 0, self.width),
                _clamp_int(y1 + random.randint(-spread_y, spread_y), 0, self.height),
            )
        self.thickness = thickness if thickness is not None else random.randint(1, 8)

    def _mutate_geometry(self, strength: float = 1.0, medium: bool = False) -> None:
        scale = 0.20 if medium else 0.05
        sigma_x = max(1.5, self.width * scale * strength)
        sigma_y = max(1.5, self.height * scale * strength)

        choice = random.random()
        if choice < 0.42:
            self.p1 = (
                _clamp_int(self.p1[0] + random.gauss(0.0, sigma_x), 0, self.width),
                _clamp_int(self.p1[1] + random.gauss(0.0, sigma_y), 0, self.height),
            )
        elif choice < 0.84:
            self.p2 = (
                _clamp_int(self.p2[0] + random.gauss(0.0, sigma_x), 0, self.width),
                _clamp_int(self.p2[1] + random.gauss(0.0, sigma_y), 0, self.height),
            )
        else:
            delta_t = random.choice([-2, -1, 1, 2]) if medium else random.choice([-1, 1])
            self.thickness = _clamp_int(self.thickness + delta_t, 1, 16)

    def draw(self, draw: ImageDraw.ImageDraw) -> None:
        if self.active:
            draw.line([self.p1, self.p2], fill=self.color, width=self.thickness)

    def clone(self) -> Line:
        return Line(
            self.width,
            self.height,
            thickness=self.thickness,
            p1=self.p1,
            p2=self.p2,
            color=self.color,
            active=self.active,
        )


# Alias para retrocompatibilidade
line = Line

SHAPE_REGISTRY: dict[str, type[Gene]] = {
    "triangle": Triangle,
    "circle": Circle,
    "rectangle": Rectangle,
    "line": Line,
}


def create_random_gene(
    width: int,
    height: int,
    shape_types: Sequence[str] = ("triangle", "circle", "rectangle"),
) -> Gene:
    """Fábrica para criar um gene aleatório dentre os tipos habilitados."""
    chosen = random.choice(shape_types)
    cls = SHAPE_REGISTRY.get(chosen.lower())
    if cls is None:
        raise ValueError(
            f"Tipo de forma '{chosen}' desconhecido. Opções: {list(SHAPE_REGISTRY)}"
        )
    return cls(width=width, height=height)
