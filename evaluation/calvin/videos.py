"""Evaluation videos: the frames drawn during the rollout, and the views of the saved files.

Frames (lane.py): observation | predicted target (| the observation with the predicted flow
as arrows), the instruction underneath, a green / red border on the end frame of a subtask.

Files:

    videos/by_id/chain_{id}_{length}.mp4             the files (length = tasks done in a row)
    videos/by_task/{task}/chain_{id}_{length}_{success|fail}.mp4
                                                     a link for every chain that attempted
                                                     the task: it succeeded at it, or it is
                                                     the task the chain failed on (tasks the
                                                     chain never reached are left out)
    videos/by_length/{length}/chain_{id}_{length}.mp4   a link per success length (0..N)

Links are relative, so the folder can be moved. Safe to run again: links are rebuilt.

    python -m evaluation.calvin.videos <eval output dir> [...]
"""

import json
import shutil
import sys
from pathlib import Path

import numpy as np

SUCCESS_RGB, FAILURE_RGB = (0, 200, 0), (220, 0, 0)
END_HOLD_SECONDS = 1.0   # the bordered end frame is held this long
CHUNK_FPS = 3            # one frame per policy call (the default)
DENSE_FPS = 30           # --dense: one frame per simulator step (CALVIN's 30 Hz control)


def _font(size):
    from PIL import ImageFont

    for name in ("DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def flow_arrows(image, mag_norm, base=None, colour=(0, 0, 0), cell=24, min_pixels=1.0):
    """Arrows for an HSV flow image (uint8 [H, W, 3]): the mean flow of each `cell` x `cell`
    block, drawn from the block centre at true length (pixels of the panel); blocks moving
    less than `min_pixels` are left bare. Drawn on `base` (same size) when given, else on
    the flow image itself."""
    import torch
    from PIL import Image, ImageDraw

    from dawn.models.pixel_motion.utils import hsv_rgb_to_flow

    rgb = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1)[None].float() / 255
    flow = hsv_rgb_to_flow(rgb, mag_norm)                              # [1, 2, H, W]
    flow = torch.nn.functional.avg_pool2d(flow, cell, cell)[0].numpy()  # [2, H/cell, W/cell]
    picture = Image.fromarray(np.ascontiguousarray(image if base is None else base))
    draw = ImageDraw.Draw(picture)
    for row in range(flow.shape[1]):
        for column in range(flow.shape[2]):
            dx, dy = float(flow[0, row, column]), float(flow[1, row, column])
            length = (dx * dx + dy * dy) ** 0.5
            if length < min_pixels:
                continue
            x0, y0 = (column + 0.5) * cell, (row + 0.5) * cell
            x1, y1 = x0 + dx, y0 + dy
            head = min(6.0, 0.4 * length + 2.0)
            ux, uy = dx / length, dy / length
            left = (x1 - head * (ux - 0.5 * uy), y1 - head * (uy + 0.5 * ux))
            right = (x1 - head * (ux + 0.5 * uy), y1 - head * (uy - 0.5 * ux))
            draw.line([(x0, y0), (x1, y1)], fill=colour, width=2)
            draw.polygon([(x1, y1), left, right], fill=colour)
    return np.asarray(picture)


def video_frame(pixels, target, instruction, border=None, flow_mag_norm=None):
    """The observation above the predicted target, with the instruction centred in a strip at
    the bottom. `border` (RGB) frames the image part: green on success, red when the step
    limit is hit. With `flow_mag_norm` the target is an HSV flow image, shown plain, and a
    third panel below repeats the observation with the predicted flow drawn on it as red
    arrows: RGB / HSV flow / arrows, top to bottom."""
    from PIL import Image, ImageDraw

    frame = pixels
    if target is not None:
        if target.shape[:2] != frame.shape[:2]:   # a target of another size than the observation
            scale = frame.shape[1] / target.shape[1]
            target = np.asarray(Image.fromarray(target).resize((frame.shape[1], frame.shape[0])))
            flow_mag_norm = None if flow_mag_norm is None else flow_mag_norm * scale
        panels = [frame, target]
        if flow_mag_norm is not None:
            panels.append(flow_arrows(target, flow_mag_norm, base=frame, colour=(255, 0, 0)))
        frame = np.concatenate(panels, axis=0)
    frame = np.array(frame, dtype=np.uint8)
    pad = (-frame.shape[1]) % 16   # width a multiple of 16 too, so the writer does not rescale
    if pad:
        frame = np.pad(frame, ((0, 0), (0, pad), (0, 0)))
    if border is not None:
        width = max(4, frame.shape[0] // 60)
        frame[:width], frame[-width:] = border, border
        frame[:, :width], frame[:, -width:] = border, border
    # strip height makes the frame a multiple of 16 high, so the video writer does not rescale
    height, total = 32 + (-(frame.shape[0] + 32)) % 16, frame.shape[1]
    strip = Image.new("RGB", (total, height), (0, 0, 0))
    draw = ImageDraw.Draw(strip)
    size = 18
    while True:
        font = _font(size)
        left, top, right, bottom = draw.textbbox((0, 0), instruction, font=font)
        if right - left <= total - 12 or size <= 9:
            break
        size -= 1
    colour = (255, 255, 255) if border is None else border
    draw.text(((total - (right - left)) // 2 - left, (height - (bottom - top)) // 2 - top),
              instruction, font=font, fill=colour)
    return np.concatenate([frame, np.asarray(strip)], axis=0)


# --------------------------------------------------------------------------- views



def organize(output):
    output = Path(output)
    videos = output / "videos"
    if not videos.is_dir():
        return None
    by_id = videos / "by_id"
    by_id.mkdir(exist_ok=True)
    for video in videos.glob("chain_*.mp4"):          # flat layout of older runs
        video.rename(by_id / video.name)
    for view in ("by_task", "by_length"):
        shutil.rmtree(videos / view, ignore_errors=True)
    contract = json.loads((output / "contract.json").read_text())
    length = int(contract["config"]["sequence_length"])
    for count in range(length + 1):
        (videos / "by_length" / str(count)).mkdir(parents=True)
    linked = 0
    for video in sorted(by_id.glob("chain_*.mp4")):
        chain = video.stem.split("_")[1]
        receipt = json.loads((output / "receipts" / f"{chain}.json").read_text())
        completed, tasks = int(receipt["completed"]), list(receipt["tasks"])
        if video.name != f"chain_{chain}_{completed}.mp4":
            video = video.rename(by_id / f"chain_{chain}_{completed}.mp4")
        (videos / "by_length" / str(completed) / video.name).symlink_to(
            Path("../../by_id") / video.name)
        for index, task in enumerate(tasks[:completed + 1]):   # done, plus the one it failed
            outcome = "success" if index < completed else "fail"
            folder = videos / "by_task" / task
            folder.mkdir(parents=True, exist_ok=True)
            (folder / f"{video.stem}_{outcome}.mp4").symlink_to(
                Path("../../by_id") / video.name)
        linked += 1
    return linked


if __name__ == "__main__":
    for path in sys.argv[1:]:
        print(path, organize(path), "videos")
