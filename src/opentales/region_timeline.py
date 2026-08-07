from __future__ import annotations

from dataclasses import dataclass

from .alignment import resolve_word_boundary
from .models import AudioRegion, ProductionPlan, ResolvedMarker, SceneTiming


class RegionResolutionError(ValueError):
    pass


@dataclass(frozen=True)
class RegionWindow:
    scene_id: str
    region: AudioRegion
    start_s: float
    end_s: float
    fade_in_ms: int
    fade_out_ms: int
    fade_curve: str


@dataclass(frozen=True)
class RegionLayout:
    markers: list[ResolvedMarker]
    marker_times: dict[tuple[str, str], float]
    windows: list[RegionWindow]


def resolve_region_layout(
    plan: ProductionPlan,
    scene_timings: list[SceneTiming],
) -> RegionLayout:
    timing_by_id = {item.scene_id: item for item in scene_timings}
    resolved_markers: list[ResolvedMarker] = []
    marker_times: dict[tuple[str, str], float] = {}
    for scene in plan.scenes:
        timing = timing_by_id[scene.id]
        for marker in scene.markers:
            relative = resolve_word_boundary(
                scene.narration,
                timing.words,
                marker.word_index,
                marker.offset_ms,
            )
            absolute = timing.start_s + relative
            marker_times[(scene.id, marker.id)] = absolute
            resolved_markers.append(
                ResolvedMarker(id=marker.id, scene_id=scene.id, time_s=absolute)
            )

    windows: list[RegionWindow] = []
    for scene in plan.scenes:
        region_by_id = {region.id: region for region in scene.regions}
        transition_out = {item.from_region: item for item in scene.transitions}
        transition_in = {item.to_region: item for item in scene.transitions}
        for transition in scene.transitions:
            outgoing = region_by_id[transition.from_region]
            incoming = region_by_id[transition.to_region]
            outgoing_duration = _duration(scene.id, outgoing, marker_times)
            incoming_duration = _duration(scene.id, incoming, marker_times)
            if transition.duration_ms / 2000 >= min(outgoing_duration, incoming_duration):
                raise RegionResolutionError(
                    f"transition {transition.from_region!r} -> "
                    f"{transition.to_region!r} is too long for its regions"
                )

        for region in scene.regions:
            start = marker_times[(scene.id, region.from_marker)] + region.from_offset_ms / 1000
            end = marker_times[(scene.id, region.to_marker)] + region.to_offset_ms / 1000
            if end <= start:
                raise RegionResolutionError(
                    f"region {region.id!r} resolved to a non-positive duration"
                )
            if start < 0:
                raise RegionResolutionError(f"region {region.id!r} starts before the timeline")
            if region.fade_in_ms + region.fade_out_ms > round((end - start) * 1000):
                raise RegionResolutionError(
                    f"region {region.id!r} fades exceed its resolved duration"
                )
            fade_in = region.fade_in_ms
            fade_out = region.fade_out_ms
            curve = region.fade_curve
            incoming = transition_in.get(region.id)
            outgoing = transition_out.get(region.id)
            if incoming:
                start = max(0, start - incoming.duration_ms / 2000)
                fade_in = incoming.duration_ms
                curve = incoming.curve
            if outgoing:
                end += outgoing.duration_ms / 2000
                fade_out = outgoing.duration_ms
                curve = outgoing.curve
            windows.append(
                RegionWindow(
                    scene_id=scene.id,
                    region=region,
                    start_s=start,
                    end_s=end,
                    fade_in_ms=fade_in,
                    fade_out_ms=fade_out,
                    fade_curve=curve,
                )
            )
    return RegionLayout(resolved_markers, marker_times, windows)


def _duration(
    scene_id: str,
    region: AudioRegion,
    marker_times: dict[tuple[str, str], float],
) -> float:
    return marker_times[(scene_id, region.to_marker)] - marker_times[(scene_id, region.from_marker)]
