import random
import numpy as np
from PIL import Image, ImageDraw


class Individual:

  def __init__(self, genes: list):
    self.genes = genes 
    self.fitness: float | None = None

  def render(self, width: int, height: int) -> np.ndarray:
    canvas = Image.new("RGBA", (width, height), (255, 255, 255, 160))
    draw = ImageDraw.Draw(canvas, "RGBA")

    for gene in self.genes:
      gene.draw(draw)

    return np.asarray(canvas.convert("RGB"), dtype=np.float32)

  def evaluate(
      self, target_arr: np.ndarray, width: int, height: int, force: bool = False
  ) -> float:
    if self.fitness is None or force:
      rendered_arr = self.render(width, height)
      self.fitness = float(np.mean((target_arr - rendered_arr) ** 2))
    return self.fitness

  def mutate(self, mutation_rate: float) -> None:
    mutated_any = False
    for gene in self.genes:
      if random.random() <= mutation_rate:
        gene.mutate()
        mutated_any = True

    if mutated_any:
      self.fitness = None

  def clone(self) -> "Individual":
    cloned = Individual([gene.clone() for gene in self.genes])
    cloned.fitness = self.fitness
    return cloned