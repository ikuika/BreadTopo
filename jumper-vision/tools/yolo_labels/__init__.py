"""Task definitions for deriving YOLO data from rendered labels."""

from collections.abc import Callable
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path

from . import jumper


@dataclass(frozen=True)
class LabelTask:
    select_instances: Callable[[dict], list[dict]]
    encode: Callable[..., list[str]]
    classes: tuple[str, ...]
    keypoint: str | None = None
    flip_indices: tuple[int, ...] = ()
    segmentation: bool = False

    def lines(self, data: dict, source: Path, width: int, height: int,
              *, bridge: bool = False, epsilon: float = 1.25) -> list[str]:
        instances = self.select_instances(data)
        if self.segmentation:
            return self.encode(instances, source, width, height, bridge, epsilon)
        return self.encode(instances, source, width, height)

    def yaml_fields(self) -> str:
        fields = ""
        if self.keypoint is not None:
            fields = (f"kpt_shape: [{len(self.flip_indices)}, 3]\n"
                      f"flip_idx: {list(self.flip_indices)}\n")
        return fields + "names:\n" + "".join(
            f"  {index}: {name}\n" for index, name in enumerate(self.classes)
        )


TASKS = {
    ("jumper", "detect"): LabelTask(jumper.instances, jumper.detect_lines, ("wire_endpoint", "wire")),
    ("jumper", "pose"): LabelTask(jumper.instances, jumper.pose_lines, ("wire_endpoint",),
                                  keypoint="wire_exit", flip_indices=(0,)),
    ("jumper", "segment"): LabelTask(jumper.instances, jumper.segment_lines, ("wire",),
                                     segmentation=True),
}


def components() -> tuple[str, ...]:
    """List the component adapters included in this source distribution."""
    return ("jumper", "resistor") if find_spec(f"{__name__}.resistor") else ("jumper",)


def get_task(component: str, task: str) -> LabelTask:
    if component == "resistor" and component in components():
        from . import resistor

        resistor_tasks = {
            "detect": LabelTask(resistor.instances, resistor.detect_lines, ("resistor_body",)),
            "pose": LabelTask(resistor.instances, resistor.pose_lines, ("resistor",),
                              keypoint="hole_mouth", flip_indices=(1, 0)),
            "segment": LabelTask(resistor.instances, resistor.segment_lines, ("resistor_body",),
                                 segmentation=True),
        }
        if task in resistor_tasks:
            return resistor_tasks[task]
    try:
        return TASKS[component, task]
    except KeyError as exc:
        raise ValueError(f"不支持的 YOLO 标签任务：{component}/{task}") from exc
