import random
from PIL import ImageDraw

class Gene:
    def __init__(self, geometry, width, height, color=None, active=True):
        self.width = width
        self.height = height
        self.color = color if color is not None else self.random_color()
        self.active = active

    #? Gera uma cor aleatória padrão RGBA
    def random_color(self):
        return (random.randint(0, 255), 
                random.randint(0, 255), 
                random.randint(0, 255),
                random.randint(20, 160))

    def draw(self, draw: ImageDraw.ImageDraw):
        raise NotImplementedError("Subclasses devem implementar draw()")

    def mutate(self):
        raise NotImplementedError("Subclasses devem implementar mutate()")

    def clone(self):
      raise NotImplementedError("Subclasses devem implementar clone()")
  
class Triangle(Gene):

    def __init__(self, width, height, vertices=None, color=None, active=True):
        super().__init__(width, height, color=color, active=active)

        if vertices is not None:
            self.vertices = list(vertices)

        else:
            self.vertices = [
                (random.randint(0, width), random.randint(0, height)) for _ in range(3)
            ]

class line(Gene):
    def __init__(self, width, height, thickness=None, p1=None, p2=None, color=None, active=True):
        super().__init__(width, height, color=color, active=active)

        self.p1 = p1 or (random.randint(0, width), random.randint(0, height))
        self.p2 = p2 or (random.randint(0, width), random.randint(0, height))
        self.thickness = (
            thickness if thickness is not None else random.randint(1, 10)
        )

    def draw(self, draw: ImageDraw.ImageDraw):
        if self.active:
            draw.line([self.p1, self.p2], fill=self.color, width=self.thickness)

class Circle(Gene):

    def __init__(self, width, height, bbox=None, color=None, active=True):
        super().__init__(width, height, color=color, active=active)

        if bbox is not None:
            self.bbox = list(bbox)
        else:
            x1, y1 = random.randint(0, width), random.randint(0, height)
            x2, y2 = random.randint(0, width), random.randint(0, height)
            self.bbox = [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]

    def draw(self, draw: ImageDraw.ImageDraw):
        if self.active:
            draw.ellipse(self.bbox, fill=self.color)