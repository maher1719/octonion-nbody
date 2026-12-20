import shutil
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter, FuncAnimation

from .domain import SimulationResult


class SimulationVideoExporter:
    """Render 2D or 3D MP4 animations directly from a SimulationResult."""

    def __init__(
        self,
        result: SimulationResult,
        fps: int = 30,
        dpi: int = 150,
        codec: str = "libx264",
        bitrate: int = 2400,
    ) -> None:
        if fps < 1 or dpi < 50:
            raise ValueError("fps must be >= 1 and dpi must be >= 50.")
        self.result = result
        self.fps = fps
        self.dpi = dpi
        self.codec = codec
        self.bitrate = bitrate

    @staticmethod
    def _ensure_ffmpeg() -> None:
        if shutil.which("ffmpeg") is None:
            raise RuntimeError(
                "ffmpeg executable not found on PATH. Install it (e.g. 'sudo apt install ffmpeg')."
            )

    @staticmethod
    def _sample_indices(total_steps: int, max_frames: int) -> np.ndarray:
        if total_steps <= max_frames:
            return np.arange(total_steps, dtype=int)
        return np.unique(np.linspace(0, total_steps - 1, max_frames, dtype=int))

    def _trajectories(self, center_body: str | None) -> dict[str, np.ndarray]:
        if center_body is not None and center_body in self.result.trajectories:
            return {
                body.name: self.result.relative_trajectory(body.name, center_body)
                for body in self.result.bodies
            }
        return dict(self.result.trajectories)

    def _save_animation(
        self,
        fig: plt.Figure,
        anim: FuncAnimation,
        output_path: str | Path,
    ) -> Path:
        self._ensure_ffmpeg()
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        writer = FFMpegWriter(
            fps=self.fps,
            codec=self.codec,
            bitrate=self.bitrate,
            extra_args=[
                "-vf",
                "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                "-pix_fmt",
                "yuv420p",
            ],
        )

        try:
            anim.save(str(out), writer=writer, dpi=self.dpi)
        finally:
            plt.close(fig)
        return out

    def export_2d_mp4(
        self,
        output_path: str | Path,
        max_frames: int = 300,
        trail_length: int | None = 180,
        center_body: str | None = None,
        bounds_au: float | None = None,
        title: str = "UOIT Non-Associative Gravity",
    ) -> Path:
        """Render a 2D orbital animation MP4 (inertial or parent-centered)."""
        trajs = self._trajectories(center_body)
        frame_ids = self._sample_indices(len(self.result.times), max_frames)

        fig, ax = plt.subplots(figsize=(9, 9), dpi=self.dpi)
        fig.patch.set_facecolor("#0B1020")
        ax.set_facecolor("#0B1020")

        if bounds_au is not None:
            limit = float(bounds_au)
        else:
            stacked = np.vstack(list(trajs.values()))
            limit = max(float(np.max(np.abs(stacked[:, :2]))) * 1.08, 1.0)

        ax.set_xlim(-limit, limit)
        ax.set_ylim(-limit, limit)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("X (AU)", color="#CBD5E1")
        ax.set_ylabel("Y (AU)", color="#CBD5E1")
        ax.tick_params(colors="#94A3B8")
        ax.grid(True, linestyle=":", color="#334155", alpha=0.6)

        lines = {}
        markers = {}
        for body in self.result.bodies:
            (line,) = ax.plot(
                [],
                [],
                color=body.color,
                lw=2.4 if body.is_intruder else 1.4,
                alpha=0.88,
            )
            (marker,) = ax.plot(
                [],
                [],
                "*" if body.is_intruder else "o",
                color=body.color,
                markersize=body.marker_size,
                label=body.name,
            )
            lines[body.name] = line
            markers[body.name] = marker

        frame_label = f"{center_body}-Centered" if center_body else "Inertial"
        title_text = ax.set_title("", color="#F8FAFC", fontsize=12, pad=12)
        ax.legend(
            loc="upper right",
            fontsize=8,
            facecolor="#111827",
            edgecolor="#334155",
            labelcolor="#E2E8F0",
        )

        def update(frame_idx: int):
            step = int(frame_ids[frame_idx])
            start = 0 if trail_length is None else max(0, step - trail_length)
            artists: list[Any] = []
            for body in self.result.bodies:
                xy = trajs[body.name]
                lines[body.name].set_data(xy[start : step + 1, 0], xy[start : step + 1, 1])
                markers[body.name].set_data([xy[step, 0]], [xy[step, 1]])
                artists.extend((lines[body.name], markers[body.name]))
            t_yr = self.result.times[step]
            title_text.set_text(f"{title} ({frame_label}) — t = {t_yr:.2f} yr")
            artists.append(title_text)
            return artists

        anim = FuncAnimation(fig, update, frames=len(frame_ids), blit=False)
        return self._save_animation(fig, anim, output_path)

    def export_3d_mp4(
        self,
        output_path: str | Path,
        max_frames: int = 240,
        trail_length: int | None = 160,
        center_body: str | None = None,
        elev: float = 25.0,
        azim_start: float = 35.0,
        azim_spin_deg: float = 45.0,
        title: str = "UOIT Non-Associative Gravity (3D)",
    ) -> Path:
        """Render a 3D orbital animation MP4 with optional camera orbit."""
        trajs = self._trajectories(center_body)
        frame_ids = self._sample_indices(len(self.result.times), max_frames)

        fig = plt.figure(figsize=(11, 8), dpi=self.dpi)
        ax = fig.add_subplot(111, projection="3d")

        stacked = np.vstack(list(trajs.values()))
        pad = 0.06 * max(float(np.max(np.abs(stacked))), 1.0)
        ax.set_xlim(stacked[:, 0].min() - pad, stacked[:, 0].max() + pad)
        ax.set_ylim(stacked[:, 1].min() - pad, stacked[:, 1].max() + pad)
        ax.set_zlim(stacked[:, 2].min() - pad, stacked[:, 2].max() + pad)
        ax.set_box_aspect([1, 1, 0.6])
        ax.set_xlabel("X (AU)", labelpad=10)
        ax.set_ylabel("Y (AU)", labelpad=10)
        ax.set_zlabel("Z (AU)", labelpad=10)

        lines = {}
        markers = {}
        for body in self.result.bodies:
            (line,) = ax.plot(
                [],
                [],
                [],
                color=body.color,
                lw=2.8 if body.is_intruder else 1.6,
            )
            (marker,) = ax.plot(
                [],
                [],
                [],
                "*" if body.is_intruder else "o",
                color=body.color,
                markersize=body.marker_size,
                label=body.name,
            )
            lines[body.name] = line
            markers[body.name] = marker

        title_text = ax.set_title("", fontsize=12, pad=14)
        ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=8)

        total = max(len(frame_ids) - 1, 1)

        def update(frame_idx: int):
            step = int(frame_ids[frame_idx])
            start = 0 if trail_length is None else max(0, step - trail_length)
            for body in self.result.bodies:
                xyz = trajs[body.name]
                lines[body.name].set_data(
                    xyz[start : step + 1, 0], xyz[start : step + 1, 1]
                )
                lines[body.name].set_3d_properties(xyz[start : step + 1, 2])
                markers[body.name].set_data([xyz[step, 0]], [xyz[step, 1]])
                markers[body.name].set_3d_properties([xyz[step, 2]])
            azim = azim_start + azim_spin_deg * (frame_idx / total)
            ax.view_init(elev=elev, azim=azim)
            title_text.set_text(f"{title} — t = {self.result.times[step]:.2f} yr")
            return []

        anim = FuncAnimation(fig, update, frames=len(frame_ids), blit=False)
        return self._save_animation(fig, anim, output_path)
