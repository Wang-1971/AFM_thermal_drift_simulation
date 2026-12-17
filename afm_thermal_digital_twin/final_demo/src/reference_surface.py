"""Synthetic, continuous reference AFM surface.

The reference surface is generated at higher spatial resolution and over a
larger domain than the nominal scan field of view.  This is necessary because
lateral thermal drift changes the actual sampling coordinates and can move
them outside the nominal image window.  The high-resolution representation is
kept as the ground truth and is evaluated by interpolation at arbitrary
(x, y) coordinates; there is no periodic wrapping and no silent coordinate
clipping.

The synthetic surface contains:

* isolated Gaussian nanoparticles of different heights;
* a regular array of smaller nanoparticles;
* one straight raised calibration bar; and
* an optional weak periodic nanoscale texture.

The module also provides an adapter for a future real AFM height map through
:meth:`ReferenceSurface.from_height_map`.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.interpolate import RegularGridInterpolator


def _default_isolated_particles() -> tuple["GaussianParticleSpec", ...]:
    return (
        GaussianParticleSpec("particle_A", 240.0, 280.0, 34.0, 9.0),
        GaussianParticleSpec("particle_B", 760.0, 290.0, 40.0, 6.5),
        GaussianParticleSpec("particle_C", 660.0, 760.0, 38.0, 8.0),
        GaussianParticleSpec("particle_D", 310.0, 740.0, 30.0, 5.5),
        GaussianParticleSpec("particle_E", 500.0, 500.0, 24.0, 7.0),
    )


def _default_particle_array() -> "ParticleArraySpec":
    return ParticleArraySpec(
        x_start_nm=470.0,
        y_start_nm=110.0,
        nx=3,
        ny=3,
        spacing_x_nm=80.0,
        spacing_y_nm=80.0,
        sigma_nm=15.0,
        height_nm=5.0,
    )


def _default_calibration_line() -> "LineFeatureSpec":
    return LineFeatureSpec(
        x_start_nm=120.0,
        y_start_nm=900.0,
        x_end_nm=480.0,
        y_end_nm=900.0,
        width_sigma_nm=10.0,
        height_nm=6.0,
    )


def _default_texture() -> "PeriodicTextureSpec":
    return PeriodicTextureSpec(
        amplitude_nm=0.35,
        wavelength_x_nm=55.0,
        wavelength_y_nm=70.0,
        phase_x_rad=0.0,
        phase_y_rad=0.0,
    )


@dataclass(frozen=True)
class GaussianParticleSpec:
    """Isotropic Gaussian nanoparticle ``h * exp(-r^2/(2 sigma^2))``."""

    label: str
    x_nm: float
    y_nm: float
    sigma_nm: float
    height_nm: float

    def __post_init__(self) -> None:
        if not isinstance(self.label, str) or not self.label.strip():
            raise ValueError("Every Gaussian particle needs a non-empty label")
        for key in ("x_nm", "y_nm", "sigma_nm", "height_nm"):
            if not np.isfinite(getattr(self, key)):
                raise ValueError(f"{key} must be finite for particle {self.label!r}")
        if self.sigma_nm <= 0.0:
            raise ValueError(f"sigma_nm must be positive for particle {self.label!r}")
        if self.height_nm <= 0.0:
            raise ValueError(f"height_nm must be positive for particle {self.label!r}")

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> "GaussianParticleSpec":
        allowed = set(cls.__dataclass_fields__)
        unknown = set(values) - allowed
        if unknown:
            raise ValueError(f"Unknown Gaussian-particle keys: {sorted(unknown)}")
        return cls(**{k: values[k] for k in values})


@dataclass(frozen=True)
class ParticleArraySpec:
    """A regular rectangular array of identical Gaussian nanoparticles."""

    x_start_nm: float
    y_start_nm: float
    nx: int
    ny: int
    spacing_x_nm: float
    spacing_y_nm: float
    sigma_nm: float
    height_nm: float

    def __post_init__(self) -> None:
        if isinstance(self.nx, bool) or isinstance(self.ny, bool):
            raise ValueError("Particle-array dimensions must be integers")
        if int(self.nx) != self.nx or int(self.ny) != self.ny:
            raise ValueError("Particle-array dimensions must be integers")
        if self.nx < 1 or self.ny < 1:
            raise ValueError("Particle-array dimensions must be >= 1")
        for key in (
            "x_start_nm",
            "y_start_nm",
            "spacing_x_nm",
            "spacing_y_nm",
            "sigma_nm",
            "height_nm",
        ):
            if not np.isfinite(getattr(self, key)):
                raise ValueError(f"{key} in particle array must be finite")
        if self.spacing_x_nm <= 0.0 or self.spacing_y_nm <= 0.0:
            raise ValueError("Particle-array spacings must be positive")
        if self.sigma_nm <= 0.0 or self.height_nm <= 0.0:
            raise ValueError("Particle-array sigma and height must be positive")

    @property
    def centers_nm(self) -> list[tuple[float, float]]:
        return [
            (
                self.x_start_nm + ix * self.spacing_x_nm,
                self.y_start_nm + iy * self.spacing_y_nm,
            )
            for ix in range(self.nx)
            for iy in range(self.ny)
        ]

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> "ParticleArraySpec":
        allowed = set(cls.__dataclass_fields__)
        unknown = set(values) - allowed
        if unknown:
            raise ValueError(f"Unknown particle-array keys: {sorted(unknown)}")
        return cls(**{k: values[k] for k in values})


@dataclass(frozen=True)
class LineFeatureSpec:
    """A straight, raised calibration bar with a Gaussian cross-section.

    The ridge follows the finite line segment from start to end.  Its
    cross-section is a function of the Euclidean distance to that segment,
    which gives a straight, capsule-shaped feature with rounded ends.
    """

    x_start_nm: float
    y_start_nm: float
    x_end_nm: float
    y_end_nm: float
    width_sigma_nm: float
    height_nm: float

    def __post_init__(self) -> None:
        for key in (
            "x_start_nm",
            "y_start_nm",
            "x_end_nm",
            "y_end_nm",
            "width_sigma_nm",
            "height_nm",
        ):
            if not np.isfinite(getattr(self, key)):
                raise ValueError(f"{key} must be finite for the calibration line")
        if self.x_start_nm == self.x_end_nm and self.y_start_nm == self.y_end_nm:
            raise ValueError("Calibration-line endpoints must be distinct")
        if self.width_sigma_nm <= 0.0 or self.height_nm <= 0.0:
            raise ValueError("Calibration-line width and height must be positive")

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> "LineFeatureSpec":
        allowed = set(cls.__dataclass_fields__)
        unknown = set(values) - allowed
        if unknown:
            raise ValueError(f"Unknown calibration-line keys: {sorted(unknown)}")
        return cls(**{k: values[k] for k in values})


@dataclass(frozen=True)
class PeriodicTextureSpec:
    """Weak sinusoidal background texture (optional)."""

    amplitude_nm: float
    wavelength_x_nm: float
    wavelength_y_nm: float
    phase_x_rad: float = 0.0
    phase_y_rad: float = 0.0

    def __post_init__(self) -> None:
        for key in (
            "amplitude_nm",
            "wavelength_x_nm",
            "wavelength_y_nm",
            "phase_x_rad",
            "phase_y_rad",
        ):
            if not np.isfinite(getattr(self, key)):
                raise ValueError(f"{key} must be finite for periodic texture")
        if self.wavelength_x_nm <= 0.0 or self.wavelength_y_nm <= 0.0:
            raise ValueError("Periodic-texture wavelengths must be positive")
        if self.amplitude_nm < 0.0:
            raise ValueError("Periodic-texture amplitude must be non-negative")

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> "PeriodicTextureSpec":
        allowed = set(cls.__dataclass_fields__)
        unknown = set(values) - allowed
        if unknown:
            raise ValueError(f"Unknown periodic-texture keys: {sorted(unknown)}")
        return cls(**{k: values[k] for k in values})


@dataclass(frozen=True)
class ReferenceSurfaceConfig:
    """Parameters controlling the synthetic reference surface and its grid."""

    name: str = "synthetic_nanoscale_surface"
    fov_width_nm: float = 1000.0
    fov_height_nm: float = 1000.0
    margin_x_nm: float = 250.0
    margin_y_nm: float = 250.0
    grid_resolution_x: int = 1201
    grid_resolution_y: int = 1201
    background_height_nm: float = 0.0
    isolated_particles: tuple[GaussianParticleSpec, ...] = field(
        default_factory=_default_isolated_particles
    )
    particle_array: ParticleArraySpec | None = field(default_factory=_default_particle_array)
    calibration_line: LineFeatureSpec | None = field(default_factory=_default_calibration_line)
    texture: PeriodicTextureSpec | None = field(default_factory=_default_texture)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("name must be a non-empty string")
        for key in (
            "fov_width_nm",
            "fov_height_nm",
            "margin_x_nm",
            "margin_y_nm",
            "background_height_nm",
        ):
            if not np.isfinite(getattr(self, key)):
                raise ValueError(f"{key} must be finite")
        if self.fov_width_nm <= 0.0 or self.fov_height_nm <= 0.0:
            raise ValueError("Field of view dimensions must be positive")
        if self.margin_x_nm < 0.0 or self.margin_y_nm < 0.0:
            raise ValueError("Reference-surface margins must be non-negative")
        for key in ("grid_resolution_x", "grid_resolution_y"):
            value = getattr(self, key)
            if isinstance(value, bool) or int(value) != value or value < 2:
                raise ValueError(f"{key} must be an integer >= 2")
            object.__setattr__(self, key, int(value))
        particles = tuple(self.isolated_particles)
        if len({p.label for p in particles}) != len(particles):
            raise ValueError("Isolated-particle labels must be unique")
        object.__setattr__(self, "isolated_particles", particles)
        if self.calibration_line is None:
            raise ValueError(
                "A straight calibration feature is required for the synthetic surface"
            )

    @property
    def x_limits_nm(self) -> tuple[float, float]:
        return (-self.margin_x_nm, self.fov_width_nm + self.margin_x_nm)

    @property
    def y_limits_nm(self) -> tuple[float, float]:
        return (-self.margin_y_nm, self.fov_height_nm + self.margin_y_nm)

    @property
    def grid_spacing_nm(self) -> tuple[float, float]:
        xlim = self.x_limits_nm
        ylim = self.y_limits_nm
        return (
            (xlim[1] - xlim[0]) / (self.grid_resolution_x - 1),
            (ylim[1] - ylim[0]) / (self.grid_resolution_y - 1),
        )

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["isolated_particles"] = [asdict(p) for p in self.isolated_particles]
        data["particle_array"] = None if self.particle_array is None else asdict(self.particle_array)
        data["calibration_line"] = None if self.calibration_line is None else asdict(self.calibration_line)
        data["texture"] = None if self.texture is None else asdict(self.texture)
        return data

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> "ReferenceSurfaceConfig":
        allowed = set(cls.__dataclass_fields__)
        unknown = set(values) - allowed
        if unknown:
            raise ValueError(f"Unknown reference-surface keys: {sorted(unknown)}")
        data = {key: values[key] for key in values if key in allowed}
        if "isolated_particles" in data:
            data["isolated_particles"] = tuple(
                GaussianParticleSpec.from_dict(item) for item in data["isolated_particles"]
            )
        if data.get("particle_array") is not None:
            data["particle_array"] = ParticleArraySpec.from_dict(data["particle_array"])
        if data.get("calibration_line") is not None:
            data["calibration_line"] = LineFeatureSpec.from_dict(data["calibration_line"])
        if data.get("texture") is not None:
            data["texture"] = PeriodicTextureSpec.from_dict(data["texture"])
        return cls(**data)


class ReferenceSurface:
    """Continuous interpolatable reference height function on a regular grid.

    Attributes
    ----------
    x_nm, y_nm:
        Strictly increasing coordinate axes of the high-resolution ground-truth
        surface, in nanometres.
    height_nm:
        Height array with shape ``(ny, nx)``, in nanometres.
    """

    def __init__(
        self,
        *,
        x_nm: np.ndarray,
        y_nm: np.ndarray,
        height_nm: np.ndarray,
        fov_width_nm: float,
        fov_height_nm: float,
        config: ReferenceSurfaceConfig | None,
        feature_catalog: Sequence[Mapping[str, Any]] = (),
        name: str = "reference_surface",
    ) -> None:
        x = np.asarray(x_nm, dtype=float)
        y = np.asarray(y_nm, dtype=float)
        z = np.asarray(height_nm, dtype=float)
        if x.ndim != 1 or y.ndim != 1 or x.size < 2 or y.size < 2:
            raise ValueError("x_nm and y_nm must be one-dimensional arrays of length >= 2")
        if z.shape != (y.size, x.size):
            raise ValueError("height_nm must have shape (len(y_nm), len(x_nm))")
        if np.any(~np.isfinite(x)) or np.any(~np.isfinite(y)):
            raise ValueError("Surface coordinate axes must be finite")
        if np.any(np.diff(x) <= 0.0) or np.any(np.diff(y) <= 0.0):
            raise ValueError("Surface coordinate axes must be strictly increasing")
        if not np.isfinite(fov_width_nm) or not np.isfinite(fov_height_nm):
            raise ValueError("Nominal FOV dimensions must be finite")
        if fov_width_nm <= 0.0 or fov_height_nm <= 0.0:
            raise ValueError("Nominal FOV dimensions must be positive")
        if z.size == 0:
            raise ValueError("Surface height array must not be empty")
        self.x_nm = x
        self.y_nm = y
        self.height_nm = z
        self.fov_width_nm = float(fov_width_nm)
        self.fov_height_nm = float(fov_height_nm)
        self.config = config
        self.name = name
        self.feature_catalog = tuple(feature_catalog)
        # Cubic interpolation is continuous with continuous first derivatives
        # and therefore avoids pixel-scale slope discontinuities in the
        # interpolated synthetic surface.  Bounds are never wrapped; values
        # outside the requested grid are explicitly NaN.
        self._interpolator = RegularGridInterpolator(
            (self.y_nm, self.x_nm),
            self.height_nm,
            method="cubic",
            bounds_error=False,
            fill_value=np.nan,
        )

    # ------------------------------------------------------------------
    # Geometry and interpolation
    # ------------------------------------------------------------------
    @property
    def x_limits_nm(self) -> tuple[float, float]:
        return float(self.x_nm[0]), float(self.x_nm[-1])

    @property
    def y_limits_nm(self) -> tuple[float, float]:
        return float(self.y_nm[0]), float(self.y_nm[-1])

    @property
    def domain_extent_nm(self) -> tuple[float, float, float, float]:
        return (
            self.x_limits_nm[0],
            self.x_limits_nm[1],
            self.y_limits_nm[0],
            self.y_limits_nm[1],
        )

    @property
    def nominal_fov_extent_nm(self) -> tuple[float, float, float, float]:
        return (0.0, self.fov_width_nm, 0.0, self.fov_height_nm)

    @property
    def grid_spacing_nm(self) -> tuple[float, float]:
        return (
            float(self.x_nm[1] - self.x_nm[0]),
            float(self.y_nm[1] - self.y_nm[0]),
        )

    def in_bounds(self, x_nm: np.ndarray, y_nm: np.ndarray) -> np.ndarray:
        x, y = np.broadcast_arrays(np.asarray(x_nm, dtype=float), np.asarray(y_nm, dtype=float))
        x0, x1 = self.x_limits_nm
        y0, y1 = self.y_limits_nm
        return (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)

    def height(self, x_nm: np.ndarray, y_nm: np.ndarray) -> np.ndarray:
        """Evaluate the continuous reference height at arbitrary coordinates.

        Values outside the generated/imported surface domain are returned as
        NaN.  This is intentional and explicit; callers must inspect
        :meth:`in_bounds` or the NaN mask to detect out-of-bounds sampling.
        The method never wraps coordinates periodically and never clips them.
        """
        x_arr, y_arr = np.broadcast_arrays(
            np.asarray(x_nm, dtype=float), np.asarray(y_nm, dtype=float)
        )
        if np.any(~np.isfinite(x_arr)) or np.any(~np.isfinite(y_arr)):
            raise ValueError("Coordinates passed to height() must be finite")
        scalar = x_arr.ndim == 0
        flat_x = np.atleast_1d(x_arr).ravel()
        flat_y = np.atleast_1d(y_arr).ravel()
        values = self._interpolator(np.column_stack([flat_y, flat_x]))
        values = values.reshape(x_arr.shape)
        if scalar:
            return float(values)
        return values

    def nominal_reference_map(
        self, n_x: int, n_y: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Sample the ground-truth surface at nominal raster pixel centres.

        Returns ``reference_height_nm, x_nominal_nm, y_nominal_nm``.  The
        nominal raster spans ``[0, fov_width] x [0, fov_height]`` with the
        first/last pixel centres half a pixel inside the image boundaries.
        """
        if n_x < 1 or n_y < 1:
            raise ValueError("Raster dimensions must be positive")
        x = (np.arange(n_x, dtype=float) + 0.5) / n_x * self.fov_width_nm
        y = (np.arange(n_y, dtype=float) + 0.5) / n_y * self.fov_height_nm
        x_grid, y_grid = np.meshgrid(x, y)
        values = self.height(x_grid, y_grid)
        return values, x_grid, y_grid

    # ------------------------------------------------------------------
    # Construction / future real-data adapter
    # ------------------------------------------------------------------
    @classmethod
    def from_height_map(
        cls,
        x_nm: np.ndarray,
        y_nm: np.ndarray,
        height_nm: np.ndarray,
        *,
        fov_width_nm: float | None = None,
        fov_height_nm: float | None = None,
        name: str = "imported_height_map",
        config: ReferenceSurfaceConfig | None = None,
        feature_catalog: Sequence[Mapping[str, Any]] = (),
    ) -> "ReferenceSurface":
        """Create a surface from a regular, empirical height map.

        This is the Phase-2 hook for real HS-AFM data.  The map must be on a
        regular grid with strictly increasing x and y axes.  No synthetic
        particles are added and the data are never relabelled as synthetic.
        """
        x = np.asarray(x_nm, dtype=float)
        y = np.asarray(y_nm, dtype=float)
        z = np.asarray(height_nm, dtype=float)
        if fov_width_nm is None:
            fov_width_nm = float(x[-1] - x[0])
        if fov_height_nm is None:
            fov_height_nm = float(y[-1] - y[0])
        return cls(
            x_nm=x,
            y_nm=y,
            height_nm=z,
            fov_width_nm=float(fov_width_nm),
            fov_height_nm=float(fov_height_nm),
            config=config,
            feature_catalog=feature_catalog,
            name=name,
        )


def _segment_distance(
    x: np.ndarray, y: np.ndarray, line: LineFeatureSpec
) -> np.ndarray:
    dx = line.x_end_nm - line.x_start_nm
    dy = line.y_end_nm - line.y_start_nm
    length_sq = dx * dx + dy * dy
    projection = ((x - line.x_start_nm) * dx + (y - line.y_start_nm) * dy) / length_sq
    projection = np.clip(projection, 0.0, 1.0)
    closest_x = line.x_start_nm + projection * dx
    closest_y = line.y_start_nm + projection * dy
    return np.hypot(x - closest_x, y - closest_y)


def build_synthetic_reference_surface(
    config: ReferenceSurfaceConfig,
) -> ReferenceSurface:
    """Generate the high-resolution synthetic reference surface."""
    x0, x1 = config.x_limits_nm
    y0, y1 = config.y_limits_nm
    x = np.linspace(x0, x1, config.grid_resolution_x)
    y = np.linspace(y0, y1, config.grid_resolution_y)
    x_grid, y_grid = np.meshgrid(x, y)
    height = np.full_like(x_grid, config.background_height_nm, dtype=float)

    catalog: list[dict[str, Any]] = []
    for particle in config.isolated_particles:
        r_sq = (x_grid - particle.x_nm) ** 2 + (y_grid - particle.y_nm) ** 2
        height += particle.height_nm * np.exp(-r_sq / (2.0 * particle.sigma_nm**2))
        catalog.append(
            {
                "label": particle.label,
                "kind": "gaussian",
                "center_x_nm": particle.x_nm,
                "center_y_nm": particle.y_nm,
                "sigma_nm": particle.sigma_nm,
                "height_nm": particle.height_nm,
            }
        )

    if config.particle_array is not None:
        array = config.particle_array
        for ix, (cx, cy) in enumerate(array.centers_nm):
            r_sq = (x_grid - cx) ** 2 + (y_grid - cy) ** 2
            height += array.height_nm * np.exp(-r_sq / (2.0 * array.sigma_nm**2))
            catalog.append(
                {
                    "label": f"array_{ix + 1:02d}",
                    "kind": "gaussian_array",
                    "center_x_nm": cx,
                    "center_y_nm": cy,
                    "sigma_nm": array.sigma_nm,
                    "height_nm": array.height_nm,
                }
            )

    if config.calibration_line is not None:
        line = config.calibration_line
        distance = _segment_distance(x_grid, y_grid, line)
        height += line.height_nm * np.exp(-(distance**2) / (2.0 * line.width_sigma_nm**2))
        catalog.append(
            {
                "label": "calibration_bar",
                "kind": "straight_ridge",
                "x_start_nm": line.x_start_nm,
                "y_start_nm": line.y_start_nm,
                "x_end_nm": line.x_end_nm,
                "y_end_nm": line.y_end_nm,
                "width_sigma_nm": line.width_sigma_nm,
                "height_nm": line.height_nm,
            }
        )

    if config.texture is not None and config.texture.amplitude_nm > 0.0:
        texture = config.texture
        height += texture.amplitude_nm * np.sin(
            2.0 * np.pi * x_grid / texture.wavelength_x_nm + texture.phase_x_rad
        ) * np.sin(
            2.0 * np.pi * y_grid / texture.wavelength_y_nm + texture.phase_y_rad
        )
        catalog.append(
            {
                "label": "periodic_texture",
                "kind": "periodic_texture",
                "amplitude_nm": texture.amplitude_nm,
                "wavelength_x_nm": texture.wavelength_x_nm,
                "wavelength_y_nm": texture.wavelength_y_nm,
                "phase_x_rad": texture.phase_x_rad,
                "phase_y_rad": texture.phase_y_rad,
            }
        )

    return ReferenceSurface(
        x_nm=x,
        y_nm=y,
        height_nm=height,
        fov_width_nm=config.fov_width_nm,
        fov_height_nm=config.fov_height_nm,
        config=config,
        feature_catalog=catalog,
        name=config.name,
    )


def validate_reference_surface_for_scan(
    surface: ReferenceSurface, scan_n_x: int, scan_n_y: int
) -> None:
    """Check that the reference grid is finer than and larger than the scan.

    The synthetic surface requirement is that the reference is generated at
    higher spatial resolution and over a larger domain than the nominal scan.
    """
    if scan_n_x < 1 or scan_n_y < 1:
        raise ValueError("Scan dimensions must be positive")
    scan_dx = surface.fov_width_nm / scan_n_x
    scan_dy = surface.fov_height_nm / scan_n_y
    ref_dx, ref_dy = surface.grid_spacing_nm
    if ref_dx > scan_dx or ref_dy > scan_dy:
        raise ValueError(
            "Reference surface grid must be finer than the nominal scan grid "
            f"(reference spacing {ref_dx:.3g}, {ref_dy:.3g} nm; "
            f"scan spacing {scan_dx:.3g}, {scan_dy:.3g} nm)"
        )
    x0, x1 = surface.x_limits_nm
    y0, y1 = surface.y_limits_nm
    if not (x0 < 0.0 and y0 < 0.0 and x1 > surface.fov_width_nm and y1 > surface.fov_height_nm):
        raise ValueError(
            "Reference surface domain must extend beyond the nominal scan FOV "
            "on all four sides"
        )
