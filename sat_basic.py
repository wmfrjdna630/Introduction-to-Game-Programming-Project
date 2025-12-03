from dataclasses import dataclass
from typing import List, Tuple
import math


# -----------------------------
# 2D 벡터 클래스
# -----------------------------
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


# -----------------------------
# Polygon SAT용 유틸 함수들
# -----------------------------
def get_axes_from_polygon(vertices: List[Vec2]) -> List[Vec2]:
    """볼록 다각형의 edge 법선 벡터들을 축(axis)로 추출"""
    axes: List[Vec2] = []
    n = len(vertices)
    for i in range(n):
        current = vertices[i]
        nxt = vertices[(i + 1) % n]
        edge = nxt - current
        normal = Vec2(-edge.y, edge.x)  # edge에 수직인 벡터
        axis = normal.normalized()
        if axis.length() != 0:
            axes.append(axis)
    return axes


def project_onto_axis(vertices: List[Vec2], axis: Vec2) -> Tuple[float, float]:
    """vertices를 axis 방향으로 투영해서 [min, max] 구간 반환"""
    # axis는 이미 normalize 되어 있다고 가정
    dots = [v.dot(axis) for v in vertices]
    return min(dots), max(dots)


def intervals_overlap(a_min: float, a_max: float, b_min: float, b_max: float) -> bool:
    """1차원 구간 [a_min, a_max], [b_min, b_max]가 겹치는지 여부"""
    return not (a_max < b_min or b_max < a_min)


def sat_collision_polygons(verticesA: List[Vec2], verticesB: List[Vec2]) -> bool:
    """
    SAT를 이용한 볼록 다각형 A, B 충돌 여부 판정 (True/False)
    verticesA, verticesB는 각각 시계/반시계 방향의 꼭짓점 리스트
    """
    axes = get_axes_from_polygon(verticesA) + get_axes_from_polygon(verticesB)

    for axis in axes:
        a_min, a_max = project_onto_axis(verticesA, axis)
        b_min, b_max = project_onto_axis(verticesB, axis)

        if not intervals_overlap(a_min, a_max, b_min, b_max):
            # 이 축이 Separating Axis → 충돌 없음
            return False

    # 어떤 축에서도 분리되지 않으면 충돌
    return True


# -----------------------------
# OBB (회전된 사각형) 전용
# -----------------------------
@dataclass
class OBB:
    center: Vec2       # 중심 위치
    half_width: float  # 가로 절반
    half_height: float # 세로 절반
    angle: float       # 라디안 단위 회전각

    def get_axes(self) -> List[Vec2]:
        """OBB의 두 축 (로컬 x, y를 회전시킨 벡터) 반환"""
        c = math.cos(self.angle)
        s = math.sin(self.angle)
        x_axis = Vec2(c, s)
        y_axis = Vec2(-s, c)
        return [x_axis.normalized(), y_axis.normalized()]

    def get_vertices(self) -> List[Vec2]:
        """월드 좌표계에서의 네 꼭짓점 반환"""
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
            # 회전
            rx = v.x * c - v.y * s
            ry = v.x * s + v.y * c
            # 이동
            verts.append(Vec2(rx + self.center.x, ry + self.center.y))

        return verts


def sat_collision_obb(obbA: OBB, obbB: OBB) -> bool:
    """OBB 두 개에 대한 SAT 충돌 여부 판정"""
    vertsA = obbA.get_vertices()
    vertsB = obbB.get_vertices()
    axes = obbA.get_axes() + obbB.get_axes()

    for axis in axes:
        a_min, a_max = project_onto_axis(vertsA, axis)
        b_min, b_max = project_onto_axis(vertsB, axis)

        if not intervals_overlap(a_min, a_max, b_min, b_max):
            return False

    return True


# -----------------------------
# 간단 테스트 코드
# -----------------------------
if __name__ == "__main__":
    # 1. 폴리곤 테스트 (겹치는 사각형 vs 안 겹치는 사각형)
    square1 = [Vec2(0, 0), Vec2(2, 0), Vec2(2, 2), Vec2(0, 2)]
    square2 = [Vec2(1, 1), Vec2(3, 1), Vec2(3, 3), Vec2(1, 3)]
    square3 = [Vec2(3.1, 0), Vec2(5.1, 0), Vec2(5.1, 2), Vec2(3.1, 2)]

    print("poly A-B overlap?", sat_collision_polygons(square1, square2))  # True 기대
    print("poly A-C overlap?", sat_collision_polygons(square1, square3))  # False 기대

    # 2. OBB 테스트 (겹치는 박스 vs 안 겹치는 박스)
    obb1 = OBB(center=Vec2(0, 0), half_width=1, half_height=1, angle=0.0)
    obb2 = OBB(center=Vec2(1.5, 0), half_width=1, half_height=1, angle=0.0)
    obb3 = OBB(center=Vec2(3.0, 0), half_width=1, half_height=1, angle=0.0)

    print("obb1-2 overlap?", sat_collision_obb(obb1, obb2))  # True 기대
    print("obb1-3 overlap?", sat_collision_obb(obb1, obb3))  # False 기대
