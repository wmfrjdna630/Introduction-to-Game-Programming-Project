from dataclasses import dataclass
from typing import List, Tuple, Optional
import math

# -----------------------------------
# 1. Vec2 & SAT + MTV (앞에서 만들었던 것 그대로)
#    - 필요하면 네 코드랑 합칠 때 중복 안 나게 조정만 해줘.
# -----------------------------------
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

    if center_dir.dot(best_axis) < 0:
        best_axis = best_axis * -1.0

    normal = best_axis
    mtv = best_axis * min_overlap

    return True, mtv, normal, min_overlap


# -----------------------------------
# 2. RigidBody 정의
# -----------------------------------
@dataclass
class RigidBody:
    pos: Vec2
    vel: Vec2
    mass: float
    restitution: float = 0.5
    is_static: bool = False

    @property
    def inv_mass(self) -> float:
        if self.is_static or self.mass <= 0:
            return 0.0
        return 1.0 / self.mass


# -----------------------------------
# 3. 충돌 해석 함수 (위치 보정 + 임펄스)
# -----------------------------------
def resolve_collision(
    bodyA: RigidBody,
    bodyB: RigidBody,
    verticesA: List[Vec2],
    verticesB: List[Vec2],
    positional_correction: bool = True,
):
    # 1) SAT + MTV로 충돌 여부와 노말/깊이 계산
    collided, mtv, normal, depth = sat_mtv_polygons(verticesA, verticesB)

    if not collided or mtv is None or normal is None:
        return  # 충돌 안 했으면 할 일 없음

    # 2) 위치 보정 (겹침 해소)
    if positional_correction:
        # 전체 inv_mass 합
        inv_mass_sum = bodyA.inv_mass + bodyB.inv_mass
        if inv_mass_sum == 0:
            # 둘 다 static인 경우
            pass
        else:
            # MTV를 질량 비율대로 나눠서 반대 방향으로 이동
            correction = mtv  # A에서 B 쪽으로 가는 벡터
            moveA = correction * (bodyA.inv_mass / inv_mass_sum)
            moveB = correction * (bodyB.inv_mass / inv_mass_sum)

            if not bodyA.is_static:
                bodyA.pos = bodyA.pos - moveA
            if not bodyB.is_static:
                bodyB.pos = bodyB.pos + moveB

    # 3) 속도 보정 (임펄스)
    # 상대 속도
    rv = bodyB.vel - bodyA.vel
    vel_along_normal = rv.dot(normal)

    # 이미 서로 멀어지는 중이면(속도가 노말 방향으로 양수) 반응 X
    if vel_along_normal > 0:
        return

    # 탄성계수 (둘 중 작은 값 사용)
    e = min(bodyA.restitution, bodyB.restitution)

    inv_mass_sum = bodyA.inv_mass + bodyB.inv_mass
    if inv_mass_sum == 0:
        return

    # 임펄스 크기 j
    j = -(1 + e) * vel_along_normal / inv_mass_sum

    impulse = normal * j

    if not bodyA.is_static:
        bodyA.vel = bodyA.vel - impulse * bodyA.inv_mass
    if not bodyB.is_static:
        bodyB.vel = bodyB.vel + impulse * bodyB.inv_mass


# -----------------------------------
# 4. 테스트: 두 사각형(축 정렬)만 가지고 확인
# -----------------------------------
def make_axis_aligned_box(center: Vec2, half_w: float, half_h: float) -> List[Vec2]:
    cx, cy = center.x, center.y
    return [
        Vec2(cx - half_w, cy - half_h),
        Vec2(cx + half_w, cy - half_h),
        Vec2(cx + half_w, cy + half_h),
        Vec2(cx - half_w, cy + half_h),
    ]


if __name__ == "__main__":
    # 바닥(Static) + 위에서 떨어지는 박스
    ground_body = RigidBody(pos=Vec2(0, 0), vel=Vec2(0, 0), mass=0, restitution=0.3, is_static=True)
    box_body = RigidBody(pos=Vec2(0, 5), vel=Vec2(0, -1), mass=1.0, restitution=0.7, is_static=False)

    dt = 0.016  # 60fps 가정
    gravity = Vec2(0, -9.8)

    for step in range(60):
        # 1) 중력 적용 (위에서 아래로 떨어지는 예시라 y-방향)
        if not box_body.is_static:
            box_body.vel = box_body.vel + gravity * dt

        # 2) 위치 업데이트
        box_body.pos = box_body.pos + box_body.vel * dt

        # 3) 각 프레임마다 collider 업데이트 (여기선 축정렬 박스)
        ground_verts = make_axis_aligned_box(ground_body.pos, 10, 0.5)
        box_verts = make_axis_aligned_box(box_body.pos, 0.5, 0.5)

        # 4) 충돌 처리
        resolve_collision(ground_body, box_body, ground_verts, box_verts)

        print(f"step {step:02d} | box pos={box_body.pos} vel={box_body.vel}")
