import math
from dataclasses import dataclass
from typing import List, Tuple, Optional

import pygame


# ============================
# 1. Vec2 & SAT + MTV
# ============================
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
    """
    SAT + MTV
    return: (collided, mtv, normal, depth)
    mtv: A를 B에서 떼어내기 위한 최소 변위 벡터 (A -> B 방향)
    normal: 충돌 노말 (단위벡터, A -> B)
    """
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

    # A -> B 방향에 맞게 축 방향 정리
    if center_dir.dot(best_axis) < 0:
        best_axis = best_axis * -1.0

    normal = best_axis
    mtv = best_axis * min_overlap

    return True, mtv, normal, min_overlap


# ============================
# 2. OBB 정의
# ============================
@dataclass
class OBB:
    center: Vec2       # 중심 위치 (픽셀 단위)
    half_width: float  # 가로 절반 길이
    half_height: float # 세로 절반 길이
    angle: float       # 라디안 단위 회전각

    def get_axes(self) -> List[Vec2]:
        c = math.cos(self.angle)
        s = math.sin(self.angle)
        x_axis = Vec2(c, s)
        y_axis = Vec2(-s, c)
        return [x_axis.normalized(), y_axis.normalized()]

    def get_vertices(self) -> List[Vec2]:
        """월드 좌표계에서의 네 꼭짓점 반환 (시계방향)"""
        hw, hh = self.half_width, self.half_height
        local = [
            Vec2(-hw, -hh),
            Vec2(hw, -hh),
            Vec2(hw, hh),
            Vec2(-hw, hh),
        ]
        c = math.cos(self.angle)
        s = math.sin(self.angle)

        verts: List[Vec2] = []
        for v in local:
            rx = v.x * c - v.y * s
            ry = v.x * s + v.y * c
            verts.append(Vec2(rx + self.center.x, ry + self.center.y))

        return verts


def sat_mtv_obb(obbA: OBB, obbB: OBB):
    vertsA = obbA.get_vertices()
    vertsB = obbB.get_vertices()
    return sat_mtv_polygons(vertsA, vertsB)


# ============================
# 3. Pygame 시각화
# ============================
def vec2_to_tuple(v: Vec2) -> Tuple[float, float]:
    return (v.x, v.y)


def draw_obb(surface, color, obb: OBB, width: int = 0):
    verts = obb.get_vertices()
    points = [vec2_to_tuple(v) for v in verts]
    pygame.draw.polygon(surface, color, points, width)


def main():
    pygame.init()
    screen_width, screen_height = 800, 600
    screen = pygame.display.set_mode((screen_width, screen_height))
    pygame.display.set_caption("SAT + MTV Visualization")

    clock = pygame.time.Clock()

    # 고정된 박스(빨강)
    obb_static = OBB(center=Vec2(400, 300), half_width=120, half_height=80, angle=math.radians(20))

    # 움직이는 박스(파랑)
    obb_move = OBB(center=Vec2(200, 150), half_width=100, half_height=50, angle=math.radians(0))

    running = True

    font = pygame.font.SysFont(None, 24)

    while running:
        dt = clock.tick(60) / 1000.0  # 초 단위 프레임 시간

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

        # ---- 입력 처리 (움직이는 박스 제어) ----
        keys = pygame.key.get_pressed()
        move_speed = 200.0
        rot_speed = math.radians(90)  # 초당 90도

        if keys[pygame.K_LEFT]:
            obb_move.center.x -= move_speed * dt
        if keys[pygame.K_RIGHT]:
            obb_move.center.x += move_speed * dt
        if keys[pygame.K_UP]:
            obb_move.center.y -= move_speed * dt
        if keys[pygame.K_DOWN]:
            obb_move.center.y += move_speed * dt

        # 회전: Q / E
        if keys[pygame.K_q]:
            obb_move.angle -= rot_speed * dt
        if keys[pygame.K_e]:
            obb_move.angle += rot_speed * dt

        # ---- SAT + MTV 계산 ----
        collided, mtv, normal, depth = sat_mtv_obb(obb_static, obb_move)

        # ---- 그리기 ----
        screen.fill((30, 30, 30))

        # 기본 색상
        color_static = (200, 60, 60)  # 빨강
        color_move = (60, 120, 220)   # 파랑

        if collided:
            # 충돌 시 조금 더 밝게 강조
            color_static = (255, 120, 120)
            color_move = (120, 180, 255)

        # 박스 그리기
        draw_obb(screen, color_static, obb_static, width=2)
        draw_obb(screen, color_move, obb_move, width=2)

        # MTV 시각화 (노란 화살표)
        if collided and mtv is not None and normal is not None:
            # MTV는 static -> move 기준으로 만들었으니까,
            # 여기서는 static 박스 중심에서 MTV 방향으로 표시해보자.
            # (직관적으로 보이기 위해 scale 살짝 키움)
            start = polygon_centroid(obb_static.get_vertices())
            end = start + (mtv * 0.5)  # 너무 길면 보기가 안 좋아서 0.5배

            start_t = vec2_to_tuple(start)
            end_t = vec2_to_tuple(end)

            pygame.draw.line(screen, (255, 255, 0), start_t, end_t, 3)

            # 화살표 머리
            dir_vec = (end - start).normalized()
            left = Vec2(-dir_vec.y, dir_vec.x)
            right = Vec2(dir_vec.y, -dir_vec.x)
            arrow_size = 10
            p1 = end
            p2 = end - dir_vec * arrow_size + left * arrow_size * 0.5
            p3 = end - dir_vec * arrow_size + right * arrow_size * 0.5
            pygame.draw.polygon(screen, (255, 255, 0), [vec2_to_tuple(p1),
                                                       vec2_to_tuple(p2),
                                                       vec2_to_tuple(p3)])

            # 텍스트로 depth 출력
            text = font.render(f"Depth: {depth:.2f}", True, (230, 230, 230))
            screen.blit(text, (10, 10))

        else:
            text = font.render("No Collision", True, (230, 230, 230))
            screen.blit(text, (10, 10))

        info1 = font.render("Arrow keys: move blue box | Q/E: rotate", True, (200, 200, 200))
        screen.blit(info1, (10, screen_height - 30))

        pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":
    main()
