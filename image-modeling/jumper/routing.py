"""发夹弯/小半径弯走线的纯 Python 求解器（毫米坐标，不依赖 Blender/mathutils）。

默认半椭圆走线在 geometry._fit_arc，弦向单调、端点不折返。真实照片里常见
"出线后先背离对端、绕一个小环再折向对端" 的发夹形状（最小弯曲半径也小于
默认 5mm 门槛），本模块用非单调弦向项补这一族：

    chord(t) = (1-c)/2 - loop * s^2 * (1+c)/2,  s=sin(pi t), c=cos(pi t)

loop > 0.25 时起点附近弦向速度为负（先背离对端），随后恢复单调前进。
抬升项与横向项沿用半椭圆参数化，保证接头竖直出线、拱高单峰。
"""

import math

ARC_STEPS = 128
ARC = tuple(
    (math.sin(math.pi * i / ARC_STEPS), math.cos(math.pi * i / ARC_STEPS))
    for i in range(ARC_STEPS + 1)
)


def eligible_wire_lengths(span_mm, stock_lengths_mm, *, max_slack_ratio=None):
    """筛出可尝试的名义线长。实际弧长、曲率和碰撞由走线求解器验证。"""
    upper = math.inf if max_slack_ratio is None else span_mm * max_slack_ratio
    return [length for length in stock_lengths_mm if span_mm + 6 < length < upper]


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _mul(a, k):
    return (a[0] * k, a[1] * k, a[2] * k)


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def _norm(a):
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def length(points):
    return sum(_norm(_sub(b, a)) for a, b in zip(points, points[1:]))


def min_bend_radius(points):
    radius = math.inf
    for a, b, c in zip(points, points[1:], points[2:]):
        ab, bc = _sub(b, a), _sub(c, b)
        cross = _norm(_cross(ab, bc))
        if cross > 1e-10:
            radius = min(radius, _norm(ab) * _norm(bc) * _norm(_sub(c, a)) / (2.0 * cross))
    return radius


def _orient(p, q, r):
    return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])


def _self_intersects(route, stride=4):
    segs = [(route[i], route[i + stride]) for i in range(0, len(route) - stride, stride)]
    for i in range(len(segs)):
        for j in range(i + 2, len(segs)):
            a, b = segs[i]
            c, d = segs[j]
            if (_orient(a, b, c) * _orient(a, b, d) < 0
                    and _orient(c, d, a) * _orient(c, d, b) < 0):
                return True
    return False


def fit_loop(start, end, length_mm, side, skew, height_bias, loop, min_radius_mm):
    """带折返环的走线；不满足长度/半径/自交约束时返回 None。"""
    chord = _sub(end, start)
    across = (-chord[1], chord[0], 0.0)
    across_norm = _norm(across)
    if across_norm <= 1e-9:
        return None
    across = _mul(across, 1.0 / across_norm)
    base = [
        _add(_add(start, _mul(chord, (1.0 - c) / 2.0 - loop * s * s * (1.0 + c) / 2.0)),
             _mul(across, s * s * (side + skew * c)))
        for s, c in ARC
    ]
    lift = [s * (1.0 + height_bias * c) for s, c in ARC]

    def points(height):
        return [_add(point, (0.0, 0.0, height * h)) for point, h in zip(base, lift)]

    low, high = 5.0, 80.0
    if not length(points(low)) <= length_mm <= length(points(high)):
        return None
    for _ in range(18):
        middle = (low + high) / 2.0
        if length(points(middle)) < length_mm:
            low = middle
        else:
            high = middle
    route = points((low + high) / 2.0)
    route[0], route[-1] = start, end
    radius = min_bend_radius(route)
    if radius < min_radius_mm + 0.2:
        return None
    if _self_intersects(route):
        return None
    return route, radius
