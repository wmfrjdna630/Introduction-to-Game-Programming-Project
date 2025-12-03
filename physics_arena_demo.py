import math
import random
from dataclasses import dataclass
from typing import List, Tuple, Optional

import pygame

@dataclass
class Vec2:
    x: float
    y: float

    def __add__(self, other: "Vec2") -> "Vec2":
        return Vec2(self.x + other.x, self.y + other.y)

    def __sub__(self, other: "Vec2") -> "Vec2":
        return Vec2(self.x - other.x, self.y - other.y)

    def __mul__(self, scalar: float) -> "Vec2":
        return Vec2(self.x * scalar, self.y * scalar)

    __rmul__ = __mul__

    def dot(self, other: "Vec2") -> float:
        return self.x * other.x + self.y * other.y

    def length(self) -> float:
        return math.hypot(self.x, self.y)

    def normalized(self) -> "Vec2":
        l = self.length()
        if l == 0:
            return Vec2(0.0, 0.0)
        return Vec2(self.x / l, self.y / l)


def get_axes_from_polygon(vertices: List[Vec2]) -> List[Vec2]:
    axes: List[Vec2] = []
    n = len(vertices)
    for i in range(n):
        current = vertices[i]
        nxt = vertices[(i + 1) % n]
        edge = nxt - current
        normal = Vec2(-edge.y, edge.x)
        axis = normal.normalized()
        if axis.length() != 0:
            axes.append(axis)
    return axes


def project_onto_axis(vertices: List[Vec2], axis: Vec2) -> Tuple[float, float]:
    dots = [v.dot(axis) for v in vertices]
    return min(dots), max(dots)


def intervals_overlap(a_min: float, a_max: float, b_min: float, b_max: float) -> bool:
    return not (a_max < b_min or b_max < a_min)


def polygon_centroid(vertices: List[Vec2]) -> Vec2:
    sx = sum(v.x for v in vertices)
    sy = sum(v.y for v in vertices)
    n = len(vertices)
    if n == 0:
        return Vec2(0.0, 0.0)
    return Vec2(sx / n, sy / n)


def sat_mtv_polygons(
    verticesA: List[Vec2],
    verticesB: List[Vec2],
) -> Tuple[bool, Optional[Vec2], Optional[Vec2], float]:
    
    axes = get_axes_from_polygon(verticesA) + get_axes_from_polygon(verticesB)

    min_overlap = float("inf")
    best_axis: Optional[Vec2] = None

    centerA = polygon_centroid(verticesA)
    centerB = polygon_centroid(verticesB)
    center_dir = centerB - centerA  # A -> B

    for axis in axes:
        axis_n = axis.normalized()
        a_min, a_max = project_onto_axis(verticesA, axis_n)
        b_min, b_max = project_onto_axis(verticesB, axis_n)

        if not intervals_overlap(a_min, a_max, b_min, b_max):
            return False, None, None, 0.0

        overlap = min(a_max, b_max) - max(a_min, b_min)

        if overlap < min_overlap:
            min_overlap = overlap
            best_axis = axis_n

    if best_axis is None:
        return True, None, None, 0.0

    # A -> B 방향으로 축 정렬
    if center_dir.dot(best_axis) < 0:
        best_axis = best_axis * -1.0

    normal = best_axis
    mtv = best_axis * min_overlap

    return True, mtv, normal, min_overlap

@dataclass
class RigidBody:
    pos: Vec2
    vel: Vec2
    angle: float
    ang_vel: float
    mass: float
    restitution: float = 0.8
    is_static: bool = False

    @property
    def inv_mass(self) -> float:
        if self.is_static or self.mass <= 0:
            return 0.0
        return 1.0 / self.mass


@dataclass
class Box:
    body: RigidBody
    half_width: float
    half_height: float

    def get_vertices(self) -> List[Vec2]:
        hw, hh = self.half_width, self.half_height
        local = [
            Vec2(-hw, -hh),
            Vec2(hw, -hh),
            Vec2(hw, hh),
            Vec2(-hw, hh),
        ]
        c = math.cos(self.body.angle)
        s = math.sin(self.body.angle)
        verts: List[Vec2] = []
        for v in local:
            rx = v.x * c - v.y * s
            ry = v.x * s + v.y * c
            verts.append(Vec2(rx + self.body.pos.x, ry + self.body.pos.y))
        return verts

def resolve_collision_boxes(
    bodyA: RigidBody,
    bodyB: RigidBody,
    vertsA: List[Vec2],
    vertsB: List[Vec2],
    arrow_dict: dict,
    positional_correction: bool = True,
):
    collided, mtv, normal, depth = sat_mtv_polygons(vertsA, vertsB)
    if not collided or mtv is None or normal is None or depth <= 0:
        return

    # MTV 화살표 저장 (빨간 화살표)
    mtv_normalized = mtv.normalized()
    mtv_arrow_length = max(30.0, mtv.length() * 0.4)
    
    # bodyA가 동적이면 bodyA에 MTV 화살표 추가
    if not bodyA.is_static:
        arrow_dict[id(bodyA)] = mtv_normalized * mtv_arrow_length
    
    # bodyB가 동적이면 bodyB에 MTV 화살표 추가 (반대 방향)
    if not bodyB.is_static:
        arrow_dict[id(bodyB)] = mtv_normalized * -mtv_arrow_length

    if positional_correction:
        inv_mass_sum = bodyA.inv_mass + bodyB.inv_mass
        if inv_mass_sum > 0:
            moveA = mtv * (bodyA.inv_mass / inv_mass_sum)
            moveB = mtv * (bodyB.inv_mass / inv_mass_sum)

            if not bodyA.is_static:
                bodyA.pos = bodyA.pos - moveA
            if not bodyB.is_static:
                bodyB.pos = bodyB.pos + moveB

    rv = bodyB.vel - bodyA.vel
    vel_along_normal = rv.dot(normal)

    if vel_along_normal > 0:
        return

    e = min(bodyA.restitution, bodyB.restitution)
    inv_mass_sum = bodyA.inv_mass + bodyB.inv_mass
    if inv_mass_sum == 0:
        return

    j = -(1 + e) * vel_along_normal / inv_mass_sum
    impulse = normal * j

    if not bodyA.is_static:
        bodyA.vel = bodyA.vel - impulse * bodyA.inv_mass
    if not bodyB.is_static:
        bodyB.vel = bodyB.vel + impulse * bodyB.inv_mass

def vec2_to_tuple(v: Vec2):
    return (v.x, v.y)


class World:
    def __init__(self):
        self.bodies: List[RigidBody] = []
        self.boxes: List[Box] = []
        self.collision_arrows: List[Tuple[Vec2, Vec2]] = []  # 노란 화살표 (속도 방향)
        self.mtv_arrows: List[Tuple[Vec2, Vec2]] = []  # 빨간 화살표 (MTV)
        # 박스별 마지막 충돌 화살표 저장 (body id -> 방향 벡터)
        self.box_arrows: dict = {}
        # 박스별 마지막 MTV 화살표 저장 (body id -> 방향 벡터)
        self.box_mtv_arrows: dict = {}

    def add_box(self, box: Box):
        self.boxes.append(box)
        self.bodies.append(box.body)

    def step(self, dt: float):
        damping = 0.999  # 속도 살짝 감쇠시켜서 폭주 방지
        for body in self.bodies:
            if body.is_static:
                continue
            body.pos = body.pos + body.vel * dt
            body.angle += body.ang_vel * dt
            body.vel = body.vel * damping

        new_mtv_arrows: dict = {}

        n = len(self.boxes)
        for i in range(n):
            for j in range(i + 1, n):
                boxA = self.boxes[i]
                boxB = self.boxes[j]
                vertsA = boxA.get_vertices()
                vertsB = boxB.get_vertices()
                resolve_collision_boxes(
                    boxA.body, boxB.body,
                    vertsA, vertsB,
                    new_mtv_arrows,
                    positional_correction=True,
                )
        
        self.box_mtv_arrows.update(new_mtv_arrows)
        
        # 화살표 길이는 속도에 비례 (최소 20, 최대 100)
        min_arrow_length = 20
        max_arrow_length = 100
        min_vel_threshold = 0.1  # 최소 속도 (이보다 작으면 화살표 제거)
        max_vel = 300.0  # 최대 속도 (이보다 크면 최대 길이)
        
        for box in self.boxes:
            if not box.body.is_static:
                vel_len = box.body.vel.length()
                if vel_len > min_vel_threshold:
                    vel_normalized = box.body.vel.normalized()
                    # 속도에 비례하여 화살표 길이 계산 (최소 속도부터 시작)
                    vel_ratio = min(1.0, vel_len / max_vel)
                    arrow_length = min_arrow_length + vel_ratio * (max_arrow_length - min_arrow_length)
                    self.box_arrows[id(box.body)] = vel_normalized * arrow_length
                elif id(box.body) in self.box_arrows:
                    del self.box_arrows[id(box.body)]
        
        self.collision_arrows.clear()
        for box in self.boxes:
            if not box.body.is_static and id(box.body) in self.box_arrows:
                center = polygon_centroid(box.get_vertices())
                arrow_dir = self.box_arrows[id(box.body)]
                start = center
                end = center + arrow_dir
                self.collision_arrows.append((start, end))
        
        self.mtv_arrows.clear()
        for box in self.boxes:
            if not box.body.is_static and id(box.body) in self.box_mtv_arrows:
                center = polygon_centroid(box.get_vertices())
                mtv_dir = self.box_mtv_arrows[id(box.body)]
                start = center
                end = center + mtv_dir
                self.mtv_arrows.append((start, end))


def draw_box(surface, color, box: Box, width: int = 0):
    verts = box.get_vertices()
    points = [vec2_to_tuple(v) for v in verts]
    pygame.draw.polygon(surface, color, points, width)


def draw_arrow(surface, start: Vec2, end: Vec2, color=(255, 255, 0), width=2):
    pygame.draw.line(surface, color, vec2_to_tuple(start), vec2_to_tuple(end), width)
    dir_vec = (end - start).normalized()
    if dir_vec.length() == 0:
        return
    
    arrow_head_length = 15
    arrow_head_width = 6
    
    perp = Vec2(-dir_vec.y, dir_vec.x)
    
    tip = end
    base = end - dir_vec * arrow_head_length
    left = base + perp * arrow_head_width
    right = base - perp * arrow_head_width
    
    pygame.draw.polygon(surface, color, [vec2_to_tuple(tip),
                                         vec2_to_tuple(left),
                                         vec2_to_tuple(right)])


def spawn_random_box(world: World, screen_w: int, screen_h: int):
    x = random.uniform(150, screen_w - 150)
    y = random.uniform(150, screen_h - 150)
    hw = random.uniform(25, 60)
    hh = random.uniform(25, 60)
    angle = random.uniform(-math.pi, math.pi)
    vx = random.uniform(-200, 200)
    vy = random.uniform(-200, 200)
    ang_vel = random.uniform(-2.0, 2.0)

    body = RigidBody(
        pos=Vec2(x, y),
        vel=Vec2(vx, vy),
        angle=angle,
        ang_vel=ang_vel,
        mass=1.0,
        restitution=0.8,
        is_static=False,
    )
    box = Box(body=body, half_width=hw, half_height=hh)
    world.add_box(box)


def create_wall_boxes(world: World, screen_w: int, screen_h: int, thickness: float = 40.0):
    top_body = RigidBody(
        pos=Vec2(screen_w / 2, thickness / 2),
        vel=Vec2(0, 0),
        angle=0.0,
        ang_vel=0.0,
        mass=0.0,
        restitution=1.0,
        is_static=True,
    )
    bottom_body = RigidBody(
        pos=Vec2(screen_w / 2, screen_h - thickness / 2),
        vel=Vec2(0, 0),
        angle=0.0,
        ang_vel=0.0,
        mass=0.0,
        restitution=1.0,
        is_static=True,
    )
    left_body = RigidBody(
        pos=Vec2(thickness / 2, screen_h / 2),
        vel=Vec2(0, 0),
        angle=0.0,
        ang_vel=0.0,
        mass=0.0,
        restitution=1.0,
        is_static=True,
    )
    right_body = RigidBody(
        pos=Vec2(screen_w - thickness / 2, screen_h / 2),
        vel=Vec2(0, 0),
        angle=0.0,
        ang_vel=0.0,
        mass=0.0,
        restitution=1.0,
        is_static=True,
    )

    top_box = Box(top_body, half_width=screen_w / 2, half_height=thickness / 2)
    bottom_box = Box(bottom_body, half_width=screen_w / 2, half_height=thickness / 2)
    left_box = Box(left_body, half_width=thickness / 2, half_height=screen_h / 2)
    right_box = Box(right_body, half_width=thickness / 2, half_height=screen_h / 2)

    world.add_box(top_box)
    world.add_box(bottom_box)
    world.add_box(left_box)
    world.add_box(right_box)


def main():
    pygame.init()
    screen_w, screen_h = 900, 600
    screen = pygame.display.set_mode((screen_w, screen_h))
    pygame.display.set_caption("Physics Arena (SAT + MTV)")

    clock = pygame.time.Clock()
    font = pygame.font.SysFont(None, 20)

    world = World()

    # 화면을 감싸는 벽 생성
    create_wall_boxes(world, screen_w, screen_h, thickness=40.0)

    # 초기 동적 박스 몇 개 생성
    for _ in range(3):
        spawn_random_box(world, screen_w, screen_h)

    running = True
    while running:
        dt = clock.tick(60) / 1000.0

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE:
                    spawn_random_box(world, screen_w, screen_h)

        world.step(dt)

        screen.fill((15, 15, 25))

        for box in world.boxes:
            if box.body.is_static:
                color = (70, 70, 90)
                w = 0
            else:
                color = (80, 170, 240)
                w = 0
            draw_box(screen, color, box, width=w)

        # 빨간 화살표 그리기 (MTV)
        for start, end in world.mtv_arrows:
            draw_arrow(screen, start, end, color=(255, 0, 0), width=2)
        
        # 노란 화살표 그리기 (속도 방향)
        for start, end in world.collision_arrows:
            draw_arrow(screen, start, end, color=(255, 255, 0), width=2)

        dyn_count = sum(1 for b in world.bodies if not b.is_static)
        info1 = font.render("SPACE: spawn new box", True, (230, 230, 230))
        info2 = font.render("Red arrows = MTV (minimum translation vectors)", True, (255, 0, 0))
        info3 = font.render("Yellow arrows = velocity direction", True, (255, 255, 0))
        info4 = font.render(f"Dynamic boxes: {dyn_count}", True, (230, 230, 230))
        screen.blit(info1, (10, 10))
        screen.blit(info2, (10, 30))
        screen.blit(info3, (10, 50))
        screen.blit(info4, (10, 70))

        pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":
    main()
