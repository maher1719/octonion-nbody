import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go

from .domain import SimulationResult


class SimulationVisualizer:
    """Stateless plotting adapters for SimulationResult."""

    @staticmethod
    def plot_dashboard_2d(
        result: SimulationResult,
        inner_radius_au: float = 2.2,
        center_body: str | None = "Sun",
        save_path: str | None = None,
    ) -> plt.Figure:
        fig, axs = plt.subplots(1, 3, figsize=(24, 6))
        has_intruder = any(body.is_intruder for body in result.bodies)
        subtitle = "With Intruder Flyby" if has_intruder else "Isolated System"
        fig.suptitle(f"UOIT Non-Associative Gravity — {subtitle}", fontsize=15, fontweight="bold")

        relative_center = (
            center_body if center_body is not None and center_body in result.trajectories else None
        )
        for body in result.bodies:
            traj = (
                result.relative_trajectory(body.name, relative_center)
                if relative_center is not None
                else result.trajectories[body.name]
            )
            if np.min(np.linalg.norm(traj[:, :2], axis=1)) <= inner_radius_au:
                axs[0].plot(traj[:, 0], traj[:, 1], color=body.color, lw=1.5)
                axs[0].plot(
                    traj[-1, 0],
                    traj[-1, 1],
                    "*" if body.is_intruder else "o",
                    color=body.color,
                    markersize=body.marker_size,
                    label=body.name,
                )

        frame_label = f"{center_body}-Centered" if relative_center is not None else "Inertial"
        axs[0].set_title(f"Inner System ({frame_label})")
        axs[0].set_xlabel("X (AU)")
        axs[0].set_ylabel("Y (AU)")
        axs[0].set_xlim(-inner_radius_au, inner_radius_au)
        axs[0].set_ylim(-inner_radius_au, inner_radius_au)
        axs[0].grid(True, linestyle=":", alpha=0.6)
        axs[0].legend(loc="upper right", fontsize=8)

        for body in result.bodies:
            traj = result.trajectories[body.name]
            axs[1].plot(
                traj[:, 0],
                traj[:, 1],
                color=body.color,
                lw=2.5 if body.is_intruder else 1.5,
            )
            axs[1].plot(
                traj[-1, 0],
                traj[-1, 1],
                "*" if body.is_intruder else "o",
                color=body.color,
                markersize=body.marker_size,
                label=body.name,
            )

        axs[1].set_title("Full System Trajectories")
        axs[1].set_xlabel("X (AU)")
        axs[1].set_ylabel("Y (AU)")
        axs[1].axis("equal")
        axs[1].grid(True, linestyle=":", alpha=0.6)
        axs[1].legend(loc="upper right", fontsize=8)

        axs[2].plot(result.times, result.energies, color="green", lw=2.0)
        axs[2].set_title("Total Energy Conservation")
        axs[2].set_xlabel("Time (Years)")
        axs[2].set_ylabel("Energy")
        axs[2].grid(True, linestyle=":", alpha=0.6)
        axs[2].text(
            0.5,
            0.1,
            f"Energy Drift: {result.energy_drift_pct:.6f}%",
            transform=axs[2].transAxes,
            fontsize=11,
            bbox=dict(facecolor="white", alpha=0.85),
            ha="center",
        )

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=240, bbox_inches="tight")
        return fig

    @staticmethod
    def plot_3d_matplotlib(
        result: SimulationResult,
        title: str = "UOIT Non-Associative Gravity — 3D View",
        elev: float = 25.0,
        azim: float = 35.0,
        save_path: str | None = None,
    ) -> plt.Figure:
        fig = plt.figure(figsize=(14, 10), dpi=120)
        ax = fig.add_subplot(111, projection="3d")

        stacked = np.vstack(list(result.trajectories.values()))
        pad = 0.05 * max(float(np.max(np.abs(stacked))), 1.0)

        for body in result.bodies:
            traj = result.trajectories[body.name]
            ax.plot(
                traj[:, 0],
                traj[:, 1],
                traj[:, 2],
                color=body.color,
                lw=3.2 if body.is_intruder else 1.8,
                label=f"{body.name} (m={body.mass:.2e})",
            )
            ax.scatter(
                traj[-1, 0],
                traj[-1, 1],
                traj[-1, 2],
                color=body.color,
                s=100 if body.is_intruder else 45,
                marker="*" if body.is_intruder else "o",
            )

        ax.set_xlabel("X (AU)", labelpad=12)
        ax.set_ylabel("Y (AU)", labelpad=12)
        ax.set_zlabel("Z (AU)", labelpad=12)
        ax.set_title(f"{title}\n{result.times[-1]:.2f} Earth Years", fontsize=14, pad=20)
        ax.set_xlim(stacked[:, 0].min() - pad, stacked[:, 0].max() + pad)
        ax.set_ylim(stacked[:, 1].min() - pad, stacked[:, 1].max() + pad)
        ax.set_zlim(stacked[:, 2].min() - pad, stacked[:, 2].max() + pad)
        ax.set_box_aspect([1, 1, 0.6])
        ax.view_init(elev=elev, azim=azim)
        ax.legend(loc="upper left", bbox_to_anchor=(1.04, 1.0), fontsize=9)
        ax.grid(True, linestyle="--", alpha=0.3)

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
        return fig

    @staticmethod
    def plot_3d_plotly(
        result: SimulationResult,
        title: str = "UOIT Non-Associative Gravity — Interactive 3D",
        save_html: str | None = None,
    ) -> go.Figure:
        fig = go.Figure()
        stacked = np.vstack(list(result.trajectories.values()))
        pad = 0.05 * max(float(np.max(np.abs(stacked))), 1.0)

        for body in result.bodies:
            traj = result.trajectories[body.name]
            fig.add_trace(
                go.Scatter3d(
                    x=traj[:, 0],
                    y=traj[:, 1],
                    z=traj[:, 2],
                    mode="lines",
                    line=dict(color=body.color, width=5 if body.is_intruder else 3),
                    name=f"{body.name} (m={body.mass:.2e})",
                )
            )
            fig.add_trace(
                go.Scatter3d(
                    x=[traj[-1, 0]],
                    y=[traj[-1, 1]],
                    z=[traj[-1, 2]],
                    mode="markers",
                    marker=dict(
                        size=8 if body.is_intruder else 5,
                        color=body.color,
                        symbol="diamond" if body.is_intruder else "circle",
                    ),
                    showlegend=False,
                )
            )

        fig.update_layout(
            title=f"{title}<br>{result.times[-1]:.2f} Earth Years",
            scene=dict(
                xaxis=dict(title="X (AU)", range=[stacked[:, 0].min() - pad, stacked[:, 0].max() + pad]),
                yaxis=dict(title="Y (AU)", range=[stacked[:, 1].min() - pad, stacked[:, 1].max() + pad]),
                zaxis=dict(title="Z (AU)", range=[stacked[:, 2].min() - pad, stacked[:, 2].max() + pad]),
                aspectmode="cube",
                camera=dict(eye=dict(x=2.5, y=2.5, z=1.5)),
                bgcolor="rgba(245,245,255,0.95)",
            ),
            width=1280,
            height=860,
            margin=dict(l=0, r=0, b=0, t=75),
            legend=dict(x=0.01, y=0.99, bgcolor="rgba(255,255,255,0.9)"),
        )
        if save_html:
            fig.write_html(save_html)
        return fig
