"""BC controls, model validation and trace drawing for the photo GUI."""

import json
from importlib.util import find_spec

import cv2
import numpy as np

_DEVELOPMENT_PRESET_MODELS = {}
if find_spec(f"{__package__}.bc_development") is not None:
    from .bc_development import PRESET_MODELS as _DEVELOPMENT_PRESET_MODELS


def validate_models(request, allowed, *, require_identity):
    if request.get("policy_model") not in allowed["policy"]:
        raise ValueError("BC 策略不在可选列表内")
    identity_seg = request.get("identity_seg_model")
    if require_identity and not identity_seg:
        raise ValueError("当前公开 BC 策略需要 B1 跳线分割模型作为线身份输入")
    if identity_seg and identity_seg not in allowed["seg"]:
        raise ValueError("线身份分割模型不在可选列表内")


def _draw_arrowhead(canvas, tail, tip, color, scale: float):
    tail = np.asarray(tail, dtype=float)
    tip = np.asarray(tip, dtype=float)
    vector = tip - tail
    length = float(np.linalg.norm(vector))
    if length < 1e-6:
        return
    unit = vector / length
    perpendicular = np.array([-unit[1], unit[0]])
    size = max(4.0, 9.0 * scale)
    base = tip - unit * size
    head = np.array([tip, base + perpendicular * size * 0.6,
                     base - perpendicular * size * 0.6], dtype=np.int32)
    cv2.fillConvexPoly(canvas, head, color, cv2.LINE_AA)


def _draw_polyline(canvas, points, color, thickness: int, dash: bool,
                   runs: int = 6, gaps: int = 4, scale: float = 1.0):
    """画点列。虚线按沿线像素距离切段（画 runs px、空 gaps px），
    追踪线的点距会随缩放变化，按段数切线在密集点列上几乎看不出间隔。"""
    pts = np.asarray(points, dtype=float)
    if len(pts) < 2:
        return
    integer = np.round(pts).astype(np.int32)
    if not dash:
        cv2.polylines(canvas, [integer], False, color, thickness, cv2.LINE_AA)
        return
    lengths = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    total = float(lengths.sum())
    if total <= 0:
        return
    cumulative = np.concatenate([[0.0], np.cumsum(lengths)])

    def point_at(distance: float):
        index = int(np.searchsorted(cumulative, distance, side="right")) - 1
        index = min(max(index, 0), len(lengths) - 1)
        span = max(float(lengths[index]), 1e-6)
        ratio = min(max((distance - cumulative[index]) / span, 0.0), 1.0)
        return pts[index] + ratio * (pts[index + 1] - pts[index])

    on = max(1.0, runs * scale)
    period = on + max(1.0, gaps * scale)
    step_index = 0
    while step_index * period < total:
        cursor = step_index * period
        stop = min(cursor + on, total)
        while cursor < stop:
            nxt = min(stop, cursor + 8.0)
            cv2.line(canvas, tuple(np.round(point_at(cursor)).astype(int)),
                     tuple(np.round(point_at(nxt)).astype(int)), color, thickness, cv2.LINE_AA)
            cursor = nxt
        step_index += 1


def draw_selected(canvas, trace, color, trace_style, line_scale):
    points = trace["path"]
    runs, gaps = trace_style["dash_on"], trace_style["dash_off"]
    base_thickness = max(2, int(round(trace_style["thickness"] * line_scale)))
    polyline = np.array(
        [[int(round(float(u))), int(round(float(v)))] for u, v in points],
        dtype=np.int32,
    )
    if trace_style["halo"]:
        # 深色描边保证追踪线压在任何颜色跳线上都能看清。
        _draw_polyline(canvas, polyline, (0, 0, 0),
                       base_thickness + max(2, int(round(2 * line_scale))),
                       trace_style["dash"], runs, gaps, line_scale)
    _draw_polyline(canvas, polyline, color, base_thickness,
                   trace_style["dash"], runs, gaps, line_scale)
    if len(polyline) >= 10:
        step = max(8, len(polyline) // 4)
        for index in range(step, len(polyline) - 1, step):
            _draw_arrowhead(canvas, polyline[max(0, index - 6)],
                            polyline[index], color, line_scale)
    reverse = trace.get("reverse") if trace_style["reverse"] else None
    if reverse and len(reverse) >= 2:
        back = np.array(
            [[int(round(float(u))), int(round(float(v)))] for u, v in reverse],
            dtype=np.int32,
        )
        back_thickness = max(1, base_thickness - max(1, int(round(line_scale))))
        if trace_style["halo"]:
            _draw_polyline(canvas, back, (0, 0, 0),
                           back_thickness + max(2, int(round(line_scale))),
                           trace_style["reverse_dash"], runs, gaps, line_scale)
        _draw_polyline(canvas, back, color, back_thickness,
                       trace_style["reverse_dash"], runs, gaps, line_scale)
        middle = len(back) // 2
        _draw_arrowhead(canvas, back[max(0, middle - 6)], back[middle],
                        color, line_scale)
    radius = max(4, int(round(6 * line_scale)))
    cv2.circle(canvas, tuple(polyline[0]), radius, (0, 0, 0), -1)
    cv2.circle(canvas, tuple(polyline[0]), radius - 2, color, -1)
    label_x, label_y = polyline[len(polyline) // 2]
    return label_x, label_y


def draw_failed(canvas, failed, visible_failed, trace_style, scale, line_scale, hex_to_bgr):
    runs, gaps = trace_style["dash_on"], trace_style["dash_off"]
    gray = hex_to_bgr(trace_style["failed_color"])
    dash_thickness = max(2, int(round(max(1, trace_style["thickness"] - 1) * line_scale)))
    for index, attempt in enumerate(failed, start=1):
        if visible_failed is not None and index - 1 < len(visible_failed) \
                and not visible_failed[index - 1]:
            continue
        points = attempt.get("path") or []
        if len(points) < 2:
            continue
        polyline = np.array(
            [[int(round(float(u))), int(round(float(v)))] for u, v in points],
            dtype=np.int32,
        )
        # 失败尝试默认灰色虚线，与选中配对的实线区分，线型可在侧栏改。
        _draw_polyline(canvas, polyline, gray, dash_thickness,
                       trace_style["failed_dash"], runs, gaps, line_scale)
        _draw_arrowhead(canvas, polyline[max(0, len(polyline) - 7)],
                        polyline[-1], gray, line_scale)
        hole = (attempt.get("endpoint") or {}).get("hole")
        label = f"F{index}" + (f" {hole}" if hole else "")
        cv2.putText(
            canvas, label, (int(polyline[-1][0]) + 6, int(polyline[-1][1]) - 6),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5 * scale, gray,
            max(1, int(2 * scale)), cv2.LINE_AA,
        )


MODEL_FIELDS = r"""
        <div id="policyGroup" class="cond hidden">
          <label class="flabel" for="policyModel">BC 策略（基于合成图训练，实拍结果仅供参考）</label>
          <div class="sel"><select id="policyModel"></select></div>
        </div>
        <div id="identityGroup" class="cond hidden">
          <label class="flabel" for="identitySegModel">线路身份分割模型（仅 6 通道策略使用）</label>
          <div class="sel"><select id="identitySegModel"></select></div>
        </div>
        <div id="identityAssignGroup" class="cond hidden">
          <label class="flabel" for="identityAssignment">线路身份分配方式（仅 6 通道策略使用）</label>
          <div class="sel"><select id="identityAssignment">
            <option value="greedy" selected>就近分配（默认）</option>
            <option value="global">全局分配（降低总匹配代价）</option>
            <option value="exit-ray-global">结合出线方向的全局分配（实拍测试效果曾下降）</option>
          </select></div>
        </div>
"""

CONTROLLER_SCRIPT = r"""
function bcPresetValue() {
  if (document.body.classList.contains("public-mode")) return "";
  const el = $("bcPreset");
  return el ? el.value : "";
}
function bcSelectRun(selectId, runId) {
  const el = $(selectId);
  if (!el) return false;
  const option = [...el.options].find((item) => item.dataset.runId === runId);
  if (!option) return false;
  el.value = option.value;
  return true;
}
const BC_PRESET_MODELS = __DEVELOPMENT_PRESET_MODELS__;
function bcHasAdditivePreset() {
  return bcPresetValue() === "path-mask-recovery";
}
function applyBcPresetModels() {
  if (!bcHasAdditivePreset()) return;
  for (const [selectId, runId] of Object.entries(BC_PRESET_MODELS)) {
    const found = bcSelectRun(selectId, runId);
    if (selectId === "policyModel" && !found) {
      setStatus("未找到开发预设所需的策略权重；请用 --policy 追加后重启", "err");
    }
  }
}
window.addEventListener("mv:models-loaded", applyBcPresetModels);
document.addEventListener("change", (event) => {
  if (event.target && event.target.id === "bcPreset") applyBcPresetModels();
});
function bcControllerPayload() {
  const preset = bcPresetValue();
  return {
    threshold: parseFloat($("threshold").value),
    single_threshold: parseFloat($("singleThreshold").value),
    arrival: parseFloat($("arrival").value),
    arrival_angle: parseFloat($("arrivalAngle").value),
    max_steps: parseInt($("maxSteps").value, 10),
    hypotheses: parseInt($("hypotheses").value, 10),
    heading_smooth: parseFloat($("headingSmooth").value),
    probe_count: parseInt($("probeCount").value, 10),
    probe_step: parseFloat($("probeStep").value),
    probe_steps: parseInt($("probeSteps").value, 10),
    color_weight: parseFloat($("colorWeight").value),
    start_color: $("startColor").checked,
    terminate_guard: $("terminateGuard").checked,
    branch_lookahead: $("branchLookahead").checked,
    jump_guard: $("jumpGuard").checked,
    jump_refinement: $("jumpRefinement").value,
    probe_rescue: $("probeRescue").checked,
    ...(preset ? {bc_preset: preset} : {}),
  };
}
""".replace("__DEVELOPMENT_PRESET_MODELS__", json.dumps(_DEVELOPMENT_PRESET_MODELS))

CONTROLLER_PANEL = r"""
      <div class="subview hidden" id="viewBc">
        <div class="subview-h">
          <button class="back" type="button" aria-label="返回主界面">&lsaquo; 返回</button>
          <span>BC 追踪参数</span>
        </div>
        <div class="subview-body">
            <style>.public-mode #bcPresetField{display:none}</style>
            <div class="field" id="bcPresetField">
              <div class="field-top">
                <label for="bcPreset">开发预设<i class="info" tabindex="0" data-tip="使用路径预测续追；已有配对保留，只对空闲端点尝试共享掩膜反向补配。">i</i></label>
              </div>
              <div class="sel"><select id="bcPreset">
                <option value="">默认（动作头）</option>
                <option value="path-mask-recovery">路径预测与掩膜补配</option>
              </select></div>
            </div>
            <div class="field">
              <div class="field-top">
                <label for="threshold">双向配对门限<i class="info" tabindex="0" data-tip="分别从两个端点沿线路追踪。只有两个方向都追到同一根线，且得分都达到此门限，才接受这组配对。门限越高，筛选越严格。">i</i></label>
                <span class="val" id="thresholdVal">-0.8</span>
              </div>
              <input id="threshold" type="range" min="-1.5" max="0" step="0.1" value="-0.8">
            </div>
            <div class="field">
              <div class="field-top">
                <label for="singleThreshold">单向补配门限<i class="info" tabindex="0" data-tip="完成双向配对后，再检查尚未配对的端点。只要有一条方向的追踪结果达到此门限，就可补成一对。降低门限会补入更多结果，也可能增加误配。">i</i></label>
                <span class="val" id="singleThresholdVal">-0.6</span>
              </div>
              <input id="singleThreshold" type="range" min="-1.5" max="0" step="0.1" value="-0.6">
            </div>
            <div class="field">
              <div class="field-top">
                <label for="arrival">到达半径<i class="info" tabindex="0" data-tip="追踪点进入目标孔中心周围的这个范围（像素）后，就视为到达。若线路经过孔口附近却没有判为到达，可适当调大。">i</i></label>
                <span class="val" id="arrivalVal">8 px</span>
              </div>
              <input id="arrival" type="range" min="2" max="32" step="1" value="8">
            </div>
            <div class="field">
              <div class="field-top">
                <label for="arrivalAngle">到达方向限制<i class="info" tabindex="0" data-tip="当多个孔都落在到达半径内时，要求追踪方向与目标孔轴线的夹角不超过此值，以排除从侧面经过的孔。角度越小限制越严格；设为 0 可关闭此限制。">i</i></label>
                <span class="val" id="arrivalAngleVal">60°</span>
              </div>
              <input id="arrivalAngle" type="range" min="0" max="180" step="5" value="60">
            </div>
            <div class="field">
              <div class="field-top">
                <label for="maxSteps">最大步数<i class="info" tabindex="0" data-tip="每次追踪最多允许前进的步数。达到上限仍未到达目标孔时，追踪会结束。较长的线路或较大的工作图像可适当增加步数。">i</i></label>
                <span class="val" id="maxStepsVal">400</span>
              </div>
              <input id="maxSteps" type="range" min="50" max="2000" step="50" value="400">
            </div>
            <div class="field">
              <div class="field-top">
                <label for="hypotheses">起始方向数<i class="info" tabindex="0" data-tip="从起点选取多少个候选方向继续完整追踪。增加方向数有助于找到正确走向，但会增加运行时间。">i</i></label>
                <span class="val" id="hypothesesVal">2</span>
              </div>
              <input id="hypotheses" type="range" min="1" max="8" step="1" value="2">
            </div>
            <div class="field">
              <div class="field-top">
                <label for="headingSmooth">方向平滑系数<i class="info" tabindex="0" data-tip="控制每一步保留多少上一时刻的行进方向。0 表示完全采用策略当前预测的方向；越接近 1，方向变化越慢。轨迹抖动时可适当调高。">i</i></label>
                <span class="val" id="headingSmoothVal">0.3</span>
              </div>
              <input id="headingSmooth" type="range" min="0" max="1" step="0.05" value="0.3">
            </div>
            <div class="field">
              <div class="field-top">
                <label for="probeCount">候选方向总数<i class="info" tabindex="0" data-tip="在起点周围均匀生成的候选方向数量。数量越多，搜索方向越细，也需要评估更多候选。">i</i></label>
                <span class="val" id="probeCountVal">16</span>
              </div>
              <input id="probeCount" type="range" min="2" max="32" step="2" value="16">
            </div>
            <div class="field">
              <div class="field-top">
                <label for="probeStep">方向探测步长<i class="info" tabindex="0" data-tip="试探每个候选方向时，每一步前进的距离（像素）。步长过大可能越过细节；减小步长会让追踪更慢。">i</i></label>
                <span class="val" id="probeStepVal">4 px</span>
              </div>
              <input id="probeStep" type="range" min="1" max="12" step="1" value="4">
            </div>
            <div class="field">
              <div class="field-top">
                <label for="probeSteps">方向探测步数<i class="info" tabindex="0" data-tip="每个候选方向先追踪多少步，再根据轨迹评分。增加步数可以利用更长的线路信息，但也更容易受途中交叉或偏移影响。">i</i></label>
                <span class="val" id="probeStepsVal">12</span>
              </div>
              <input id="probeSteps" type="range" min="2" max="24" step="1" value="12">
            </div>
            <div class="field">
              <div class="field-top">
                <label for="colorWeight">线色权重<i class="info" tabindex="0" data-tip="控制颜色连续性在追踪评分中的影响。增大后更倾向沿颜色相近的线前进；反光、阴影或线色不明显时可调低。">i</i></label>
                <span class="val" id="colorWeightVal">2</span>
              </div>
              <input id="colorWeight" type="range" min="0" max="6" step="0.5" value="2">
            </div>
            <label class="check">
              <input id="probeRescue" type="checkbox" checked>
              <span>重试未配对端点<i class="info" tabindex="0" data-tip="双向配对后，对仍未配对的端点重新尝试起始方向，帮助找回首次选错方向的线路。">i</i></span><span class="note">重新尝试起始方向</span>
            </label>
            <label class="check">
              <input id="startColor" type="checkbox" checked>
              <span>按起点线色排序<i class="info" tabindex="0" data-tip="比较起点附近的线色，并据此调整候选起始方向的优先顺序。若照片颜色受光照影响明显，可关闭此项。">i</i></span><span class="note">优先尝试颜色相近的方向</span>
            </label>
            <label class="check">
              <input id="terminateGuard" type="checkbox">
              <span>无目标孔时忽略终止信号<i class="info" tabindex="0" data-tip="策略发出终止信号、但附近没有可到达的目标孔时，忽略这次信号并继续追踪。可用于检查发夹弯等线路是否被过早截断。">i</i></span><span class="note">排查线路被提前截断</span>
            </label>
            <label class="check">
              <input id="branchLookahead" type="checkbox">
              <span>比较交叉处的分支<i class="info" tabindex="0" data-tip="遇到可能的交叉时，分别沿候选分支短程追踪，再比较两条路径的得分。">i</i></span><span class="note">短程比较候选路径</span>
            </label>
            <label class="check">
              <input id="jumpGuard" type="checkbox" checked>
              <span>检查跨步落点<i class="info" tabindex="0" data-tip="策略尝试跨过一段线路后，若落点不在线路身份掩膜上，就改为普通小步前进，以减少跳到相邻线路的情况。">i</i></span><span class="note">落点不在线路掩膜上时改为小步前进</span>
            </label>
            <label class="flabel" for="jumpRefinement">跨步落点修正<i class="info" tabindex="0" data-tip="选择策略跨步后的落点处理方式：按线路身份掩膜校正落点、从落点反向追踪两步确认，或保留策略原始落点。">i</i></label>
            <div class="sel"><select id="jumpRefinement">
              <option value="off">保持策略预测的落点</option>
              <option value="landing">按当前线路掩膜校正落点</option>
              <option value="reverse">从落点反向追踪两步确认</option>
            </select></div>

        </div>
      </div>
"""

TRACE_PANEL = r"""
      <div class="subview hidden" id="viewTrace">
        <div class="subview-h">
          <button class="back" type="button" aria-label="返回主界面">&lsaquo; 返回</button>
          <span>追踪线样式</span>
        </div>
        <div class="subview-body">
            <div class="field">
              <div class="field-top">
                <label for="traceWidth">线宽</label>
                <span class="val"><b id="traceWidthVal">3</b> px</span>
              </div>
              <input id="traceWidth" type="range" min="1" max="10" step="1" value="3">
            </div>
            <div class="row">
              <span>配色</span>
              <div class="sel sm"><select id="traceColorMode">
                <option value="palette">按跳线分色</option>
                <option value="single">单一颜色</option>
              </select></div>
            </div>
            <div class="row" id="traceColorRow">
              <span>单一颜色</span><input id="traceColor" type="color" value="#00ff00">
            </div>
            <div class="tg-grid" style="margin:2px 0 6px">
              <label class="tg"><input id="traceDash" type="checkbox"><span>正向轨迹用虚线</span></label>
              <label class="tg"><input id="traceReverse" type="checkbox" checked><span>显示反向轨迹<i class="info" tabindex="0" data-tip="配对时会从线路两端分别追踪。开启后同时显示反向追踪的路径，方便对照两次结果。">i</i></span></label>
              <label class="tg"><input id="traceReverseDash" type="checkbox" checked><span>反向虚线</span></label>
              <label class="tg"><input id="traceHalo" type="checkbox" checked><span>深色描边</span></label>
            </div>
            <div class="row">
              <span>虚线段长 / 间隔</span>
              <span style="display:flex;align-items:center;gap:5px">
                <input id="dashOn" type="number" class="num" min="1" max="40" value="6">
                <i style="color:#3d4759;font-style:normal">/</i>
                <input id="dashOff" type="number" class="num" min="1" max="40" value="4">
              </span>
            </div>
            <div class="row" style="margin-bottom:0">
              <span>失败追踪线</span>
              <span style="display:flex;align-items:center;gap:8px">
                <label class="check" style="margin:0"><input id="failedDash" type="checkbox" checked>虚线</label>
                <input id="failedColor" type="color" value="#a0a0a0">
              </span>
            </div>

        </div>
      </div>
"""
