from dataclasses import dataclass
from typing import List, Tuple, Optional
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
    dots = [v.dot(axis) for v in vertices]
    return min(dots), max(dots)


def intervals_overlap(a_min: float, a_max: float, b_min: float, b_max: float) -> bool:
    """1차원 구간 [a_min, a_max], [b_min, b_max]가 겹치는지 여부"""
    return not (a_max < b_min or b_max < a_min)


def polygon_centroid(vertices: List[Vec2]) -> Vec2:
    """단순한 평균으로 중심점 근사(볼록/오목 둘 다 대충 중심 역할)"""
    sx = sum(v.x for v in vertices)
    sy = sum(v.y for v in vertices)
    n = len(vertices)
    if n == 0:
        return Vec2(0.0, 0.0)
    return Vec2(sx / n, sy / n)


# -----------------------------
# SAT 기본판 (True/False만)
# -----------------------------
def sat_collision_polygons(verticesA: List[Vec2], verticesB: List[Vec2]) -> bool:
    """
    SAT를 이용한 볼록 다각형 A, B 충돌 여부 판정 (True/False)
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
# SAT + MTV (최소 변위 벡터) 버전
# -----------------------------
def sat_mtv_polygons(
    verticesA: List[Vec2],
    verticesB: List[Vec2],
) -> Tuple[bool, Optional[Vec2], Optional[Vec2], float]:
    """
    SAT를 이용해
    - collided: 충돌 여부
    - mtv: 최소 변위 벡터 (A에서 B 방향)
    - normal: 충돌 노말 (단위벡터, A→B 방향)
    - depth: penetration 깊이(스칼라)

    를 계산해서 반환.

    충돌이 없으면 (False, None, None, 0.0) 반환.
    """
    axes = get_axes_from_polygon(verticesA) + get_axes_from_polygon(verticesB)

    min_overlap = float("inf")
    best_axis: Optional[Vec2] = None

    # 중심점(대략적인 위치) 계산 → MTV 방향 정할 때 사용
    centerA = polygon_centroid(verticesA)
    centerB = polygon_centroid(verticesB)
    center_dir = centerB - centerA  # A에서 B를 향하는 대략적인 방향

    for axis in axes:
        axis_n = axis.normalized()
        a_min, a_max = project_onto_axis(verticesA, axis_n)
        b_min, b_max = project_onto_axis(verticesB, axis_n)

        if not intervals_overlap(a_min, a_max, b_min, b_max):
            # 분리 축 발견 → 충돌 없음
            return False, None, None, 0.0

        # 겹친 양(Overlap 깊이) 계산
        overlap = min(a_max, b_max) - max(a_min, b_min)

        # 가장 적게 겹친 축 찾기
        if overlap < min_overlap:
            min_overlap = overlap
            best_axis = axis_n

    # 여기까지 왔다 = 모든 축에서 겹쳤다 = 충돌 O
    if best_axis is None:
        # 이론상 여기 들어오면 안 되긴 하는데, 방어 코드
        return True, None, None, 0.0

    # MTV 방향 결정:
    # A에서 B로 가는 방향(center_dir)과 best_axis가 비슷한 방향이 되도록
    if center_dir.dot(best_axis) < 0:
        best_axis = best_axis * -1.0

    normal = best_axis  # 단위 벡터
    mtv = best_axis * min_overlap  # 밀어낼 최소 벡터

    return True, mtv, normal, min_overlap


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
            # 회전
            rx = v.x * c - v.y * s
            ry = v.x * s + v.y * c
            # 이동
            verts.append(Vec2(rx + self.center.x, ry + self.center.y))

        return verts


def sat_collision_obb(obbA: OBB, obbB: OBB) -> bool:
    """OBB 두 개에 대한 SAT 충돌 여부 판정 (True/False)"""
    vertsA = obbA.get_vertices()
    vertsB = obbB.get_vertices()
    # 폴리곤 SAT 기본판 재활용
    return sat_collision_polygons(vertsA, vertsB)


def sat_mtv_obb(
    obbA: OBB,
    obbB: OBB,
) -> Tuple[bool, Optional[Vec2], Optional[Vec2], float]:
    """
    OBB 두 개에 대한 SAT + MTV 계산.
    내부적으로 다각형 SAT+MTV(sat_mtv_polygons)를 사용.
    """
    vertsA = obbA.get_vertices()
    vertsB = obbB.get_vertices()
    return sat_mtv_polygons(vertsA, vertsB)


# -----------------------------
# 간단 테스트 코드
# -----------------------------
if __name__ == "__main__":
    # 1. 폴리곤 테스트 (겹치는 사각형 vs 안 겹치는 사각형)
    square1 = [Vec2(0, 0), Vec2(2, 0), Vec2(2, 2), Vec2(0, 2)]
    square2 = [Vec2(1, 1), Vec2(3, 1), Vec2(3, 3), Vec2(1, 3)]
    square3 = [Vec2(3.1, 0), Vec2(5.1, 0), Vec2(5.1, 2), Vec2(3.1, 2)]

    print("== Polygon SAT 기본 ==")
    print("poly A-B overlap?", sat_collision_polygons(square1, square2))  # True 기대
    print("poly A-C overlap?", sat_collision_polygons(square1, square3))  # False 기대

    print("\n== Polygon SAT + MTV ==")
    collided, mtv, normal, depth = sat_mtv_polygons(square1, square2)
    print("A-B collided?", collided)
    if collided:
        print("  depth :", depth)
        print("  normal:", normal)
        print("  mtv   :", mtv)

    collided, mtv, normal, depth = sat_mtv_polygons(square1, square3)
    print("A-C collided?", collided)
    if collided:
        print("  depth :", depth)
        print("  normal:", normal)
        print("  mtv   :", mtv)

    # 2. OBB 테스트 (하나는 회전시켜 보기)
    print("\n== OBB SAT + MTV ==")
    obb1 = OBB(center=Vec2(0, 0), half_width=1, half_height=2, angle=math.radians(0))
    obb2 = OBB(center=Vec2(1.0, 0.5), half_width=1, half_height=1, angle=math.radians(30))
    obb3 = OBB(center=Vec2(4.0, 0.0), half_width=1, half_height=1, angle=math.radians(0))

    print("obb1-2 collided?", sat_collision_obb(obb1, obb2))
    col, mtv, normal, depth = sat_mtv_obb(obb1, obb2)
    print("  with MTV ->", col)
    if col:
        print("    depth :", depth)
        print("    normal:", normal)
        print("    mtv   :", mtv)

    print("obb1-3 collided?", sat_collision_obb(obb1, obb3))
    col, mtv, normal, depth = sat_mtv_obb(obb1, obb3)
    print("  with MTV ->", col)
    if col:
        print("    depth :", depth)
        print("    normal:", normal)
        print("    mtv   :", mtv)
