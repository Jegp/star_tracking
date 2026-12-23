"""Render raw events, persistent tracks, and five temporal fields with Faery."""

from __future__ import annotations

import math
import pathlib
from functools import lru_cache

import numpy
from PIL import Image, ImageDraw, ImageFont

import evaluate
import event_io

FPS = evaluate.READOUT_FPS
TEMPORAL_FPS = evaluate.TEMPORAL_FPS
PANEL_SCALE = 2.0
TEMPORAL_DISPLAY_SCALE = 0.0358327813447
RESIDUAL_THRESHOLD = 2.0


@lru_cache(maxsize=None)
def _font(size: int):
    try:
        return ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", size
        )
    except OSError:
        return ImageFont.load_default()


def _draw_vector(draw, x, y, vector, color, seconds, max_length):
    dx, dy = vector * seconds
    length = float(numpy.linalg.norm([dx, dy]))
    if length > max_length:
        dx, dy = dx * max_length / length, dy * max_length / length
    end_x = x + float(dx) * PANEL_SCALE
    end_y = y + float(dy) * PANEL_SCALE
    draw.line((x, y, end_x, end_y), fill=color, width=2)
    draw.ellipse((end_x - 2, end_y - 2, end_x + 2, end_y + 2), fill=color)


def _temporal_panel(field, color_table, size):
    normalized = numpy.clip(
        field.detach().numpy() / TEMPORAL_DISPLAY_SCALE, 0, 1
    ) ** (1 / 3)
    indices = numpy.rint(normalized * (len(color_table) - 1)).astype(numpy.intp)
    return Image.fromarray(color_table[indices], mode="RGBA").resize(
        size, Image.Resampling.BILINEAR
    )


def render_video(
    results,
    output: pathlib.Path,
    start_s: float = 120.0,
    end_s: float = 150.0,
    speed: float = 10.0,
) -> pathlib.Path:
    """Render a seven-panel video that plays forward and then backward."""

    if not math.isfinite(speed) or speed <= 0:
        raise ValueError("speed must be positive and finite")
    faery = event_io.faery_module()
    metadata = event_io.read_metadata()
    end_s = min(end_s, float(metadata["duration_seconds"]))
    if start_s < 0 or end_s <= start_s:
        raise ValueError("invalid demo interval")
    width, height = metadata["dimensions"]
    frame_count = math.ceil((end_s - start_s) * FPS)
    if len(results) != frame_count:
        raise RuntimeError(f"expected {frame_count} results, got {len(results)}")
    if any("temporal" not in result or "flow" not in result for result in results):
        raise ValueError("each result needs temporal and flow fields")

    raw = event_io.load_events()
    events = event_io.faery_events(
        raw, int(metadata["first_timestamp_us"]), start_s, end_s, faery
    )
    regular = (
        faery.events_stream_from_array(events, dimensions=(width, height))
        .regularize(frequency_hz=FPS, start=start_s * faery.s)
        .packet_slice(0, frame_count)
    )
    backgrounds = [
        frame.pixels.copy()
        for frame in regular.render(
            decay="exponential", tau=faery.s, colormap=faery.colormaps.batlow
        ).scale(PANEL_SCALE)
    ]
    if len(backgrounds) != frame_count:
        raise RuntimeError("rendered frame count mismatch")

    panel_height, panel_width = backgrounds[0].shape[:2]
    gap, header, footer = 16, 96, 44
    canvas_width = 2 * panel_width + gap
    right_x = panel_width + gap
    temporal_scales = evaluate.TEMPORAL_SCALES
    temporal_header = 50
    temporal_panel_width = (canvas_width - (len(temporal_scales) - 1) * gap) // len(
        temporal_scales
    )
    temporal_panel_height = 2 * round(
        panel_height * temporal_panel_width / panel_width / 2
    )
    temporal_y = header + panel_height + temporal_header
    canvas_height = temporal_y + temporal_panel_height + footer
    if canvas_width % 2 or canvas_height % 2:
        raise ValueError("MP4 dimensions must be even")
    temporal_row_width = (
        len(temporal_scales) * temporal_panel_width + (len(temporal_scales) - 1) * gap
    )
    temporal_x0 = (canvas_width - temporal_row_width) // 2
    temporal_positions = [
        temporal_x0 + index * (temporal_panel_width + gap)
        for index in range(len(temporal_scales))
    ]
    temporal_size = (temporal_panel_width, temporal_panel_height)
    color_table = numpy.rint(faery.colormaps.gray.rgba * 255).astype(numpy.uint8)
    poster = None
    index = 0
    flow_ready = False

    def get_frame(_time):
        nonlocal index, poster, flow_ready
        result = results[index]
        frame_flow = result["flow"]
        if frame_flow["residual_valid"].any():
            flow_ready = True
        image = Image.new("RGBA", (canvas_width, canvas_height), (7, 12, 24, 255))
        image.paste(Image.fromarray(backgrounds[index], mode="RGBA"), (0, header))
        image.paste(
            Image.new("RGBA", (panel_width, panel_height), (10, 18, 32, 255)),
            (right_x, header),
        )
        fields = result["temporal"]
        if fields.shape[0] != len(temporal_scales):
            raise ValueError("temporal field count does not match the configuration")
        for x, field in zip(temporal_positions, fields):
            image.paste(_temporal_panel(field, color_table, temporal_size), (x, temporal_y))

        draw = ImageDraw.Draw(image)
        draw.text(
            (12, 8),
            "Spatio-temporal receptive fields for star tracking",
            font=_font(24),
            fill=(240, 245, 255, 255),
        )
        draw.text(
            (12, 38),
            f"Ram Stars | {TEMPORAL_FPS:g} Hz temporal / {FPS:g} Hz tracking | {speed:g}x forward + reverse",
            font=_font(14),
            fill=(170, 190, 215, 255),
        )
        draw.text(
            (12, 65),
            "Raw recording (all events)",
            font=_font(15),
            fill=(220, 230, 245, 255),
        )
        draw.text(
            (right_x, 65),
            "Persistent trails + shared flow",
            font=_font(15),
            fill=(220, 230, 245, 255),
        )
        for x in (0, right_x):
            draw.rectangle(
                (x, header, x + panel_width - 1, header + panel_height - 1),
                outline=(70, 85, 110, 255),
                width=1,
            )

        center = frame_flow["center"]
        flow_text = (
            f"shared flow=({center[0]:.2f}, {center[1]:.2f}) px/s"
            if flow_ready
            else "estimating shared flow..."
        )
        draw.text(
            (right_x + 12, header + 12),
            flow_text,
            font=_font(14),
            fill=(200, 220, 240, 255),
        )
        points = frame_flow["points"]
        valid = frame_flow["valid"]
        residual_valid = frame_flow["residual_valid"]
        for row_index, path in enumerate(frame_flow["paths"]):
            if not valid[row_index]:
                continue
            residual_speed = float(numpy.linalg.norm(frame_flow["residual"][row_index]))
            if not flow_ready:
                color = (80, 180, 200, 255)
            elif residual_speed <= RESIDUAL_THRESHOLD:
                color = (0, 255, 255, 255)
            else:
                color = (255, 60, 255, 255)
            if len(path) > 1:
                coordinates = [
                    (
                        right_x + float(x) * PANEL_SCALE,
                        header + float(y) * PANEL_SCALE,
                    )
                    for x, y in path
                ]
                draw.line(coordinates, fill=(45, 90, 130, 255), width=1)
            x, y = points[row_index, :2]
            cx = right_x + float(x) * PANEL_SCALE
            cy = header + float(y) * PANEL_SCALE
            radius = max(4, round(3 * PANEL_SCALE))
            draw.ellipse(
                (cx - radius, cy - radius, cx + radius, cy + radius),
                outline=color,
                width=2,
            )
            draw.ellipse((cx - 1, cy - 1, cx + 1, cy + 1), fill=(255, 255, 255, 255))
            _draw_vector(
                draw,
                cx,
                cy,
                frame_flow["flow"][row_index],
                (80, 200, 255, 255),
                seconds=2.0,
                max_length=12.0,
            )
            if residual_valid[row_index] and residual_speed > RESIDUAL_THRESHOLD:
                _draw_vector(
                    draw,
                    cx,
                    cy,
                    frame_flow["residual"][row_index],
                    color,
                    seconds=3.0,
                    max_length=15.0,
                )

        upper_bottom = header + panel_height
        draw.text(
            (12, upper_bottom + 6),
            "Temporal receptive-field output | shared fixed scale | gamma 1/3",
            font=_font(13),
            fill=(170, 190, 215, 255),
        )
        for x, scale in zip(temporal_positions, temporal_scales):
            draw.text(
                (x + 4, upper_bottom + 27),
                f"τ = {scale:g} s",
                font=_font(14),
                fill=(220, 230, 245, 255),
            )
            draw.rectangle(
                (
                    x,
                    temporal_y,
                    x + temporal_panel_width - 1,
                    temporal_y + temporal_panel_height - 1,
                ),
                outline=(70, 85, 110, 255),
                width=1,
            )

        source_time = start_s + (index + 1) / FPS
        draw.text(
            (12, temporal_y + temporal_panel_height + 7),
            f"t={source_time:06.2f}s | lines=recent paths | arrows=velocity/residual",
            font=_font(13),
            fill=(220, 230, 245, 255),
        )
        draw.text(
            (12, temporal_y + temporal_panel_height + 25),
            "Cyan=shared-flow tracks | magenta=residual candidates (unconfirmed) | gray=flow warming",
            font=_font(12),
            fill=(255, 190, 120, 255),
        )
        if index == frame_count // 2:
            poster = image.copy()
        index += 1
        return numpy.ascontiguousarray(numpy.asarray(image), dtype=numpy.uint8)

    output.parent.mkdir(parents=True, exist_ok=True)
    faery.frame_stream_from_function(
        start_t=start_s * faery.s,
        frequency_hz=FPS,
        dimensions=(canvas_width, canvas_height),
        frame_count=frame_count,
        get_frame=get_frame,
    ).to_file(
        output,
        frame_rate=FPS * speed,
        crf=18.0,
        preset="medium",
        rewind=True,
    )
    if index != frame_count:
        raise RuntimeError(f"encoded {index} frames, expected {frame_count}")
    if poster is not None:
        poster.save(output.with_name(output.stem + "_poster.png"))
    return output
