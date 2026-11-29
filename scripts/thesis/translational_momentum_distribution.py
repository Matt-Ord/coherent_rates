"""Plot the thermal distribution of quantum translational momentum.

The translational ISF, which is the cosine transform of the distribution, is
also compared between xenon on Pt(111), hydrogen on Pt(111) and the classical
limit. Time is scaled as dk t sqrt(k_B T / 2 m), in which the classical ISF is
independent of mass.

The translational momentum of each Bloch eigenstate is the magnitude of its
diagonal momentum, |<n|p|n>|, and each eigenstate is weighted by its Boltzmann
factor. The distribution is compared with the exact classical distribution on
the same potential, which in units of sqrt(m k_B T) is independent of mass.

The figures mirror translational_momentum_distribution.{flat,corrugated}.pdf in
thesis_calculations, which show the classical distribution.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from matplotlib.legend_handler import HandlerTuple
from matplotlib.patches import Patch
from scipy.constants import Boltzmann, hbar
from scipy.integrate import quad
from scipy.interpolate import CubicSpline
from scipy.linalg import eigvalsh_tridiagonal
from scipy.ndimage import gaussian_filter1d
from scipy.special import ellipk

from coherent_rates.system import (
    HYDROGEN_PLATINUM_SYSTEM_1D,
    HYDROGEN_PLATINUM_TEMPERATURE,
    XENON_PLATINUM_SYSTEM_1D,
    XENON_PLATINUM_TEMPERATURE,
    PeriodicSystem1d,
)
from coherent_rates.util import (
    CAM_BLUE,
    get_fancy_figure,
    get_thesis_figure,
)

P_RANGE = (0.0, 4.0)
N_GRID = 4000
BROADENING = 0.01
N_K_INTERPOLATED = 100000


def _get_band_energies(
    system: PeriodicSystem1d,
    temperature: float,
    n_k: int = 400,
) -> np.ndarray[Any, np.dtype[np.float64]]:
    """Return E_n(k) on the cosine potential, shape (n_bands, n_k), k in FFT order.

    The Bloch Hamiltonian is tridiagonal in a plane wave basis. Every band
    below E_b + 30 k_B T is kept, which heavy adsorbates need many of.
    """
    k_scale = 2 * np.pi / system.lattice_constant
    e_recoil = (hbar * k_scale) ** 2 / (2 * system.mass)
    top = system.barrier_energy + 30 * Boltzmann * temperature
    n_g = int(np.sqrt(top / e_recoil)) + 12
    g = np.arange(-n_g, n_g + 1)
    off_diagonal = np.full(g.size - 1, -system.barrier_energy / 4)

    def bands(k: float) -> np.ndarray[Any, np.dtype[np.float64]]:
        diagonal = e_recoil * (k + g) ** 2 + system.barrier_energy / 2
        return eigvalsh_tridiagonal(diagonal, off_diagonal)

    n_bands = int(np.sum(bands(0) < top))
    return np.array([bands(k)[:n_bands] for k in np.fft.fftfreq(n_k)]).T


def _get_quantum_translational_momentum(
    system: PeriodicSystem1d,
    temperature: float,
) -> tuple[
    np.ndarray[Any, np.dtype[np.float64]],
    np.ndarray[Any, np.dtype[np.float64]],
]:
    """Return |<n|p|n>| / sqrt(m k_B T) and the thermal weight of each state.

    Both are returned with shape (n_bands, n_k).

    In 1D, the diagonal momentum of a Bloch state is <n|p|n> = (m / hbar)
    dE_n / dk. Each band E_n(k) is interpolated with a periodic spline, and
    sampled on a dense grid of k, which removes the noise from sampling a
    finite number of k points. The van Hove singularities at the maximum
    speed of each band remain, as they are a property of the band structure.
    """
    energies = _get_band_energies(system, temperature)

    # The k points are stored in FFT order, so the band is sorted into
    # [-pi / dx, pi / dx) and closed at pi / dx for the periodic spline
    n_k = energies.shape[1]
    k_scale = 2 * np.pi / system.lattice_constant
    order = np.argsort(np.fft.fftfreq(n_k))
    k = np.append(np.sort(np.fft.fftfreq(n_k)), 0.5) * k_scale
    sorted_energies = energies[:, order]
    spline = CubicSpline(
        k,
        np.concatenate([sorted_energies, sorted_energies[:, :1]], axis=1),
        axis=1,
        bc_type="periodic",
    )

    k_dense = np.linspace(-0.5, 0.5, N_K_INTERPOLATED, endpoint=False) * k_scale
    energies_dense = spline(k_dense)
    momentum = np.abs(system.mass * spline(k_dense, 1) / hbar)

    kbt = Boltzmann * temperature
    weights = np.exp(-(energies_dense - np.min(energies_dense)) / kbt)
    weights /= np.sum(weights)
    return momentum / np.sqrt(system.mass * kbt), weights


def _get_classical_translational_momentum(
    barrier_energy_ratio: float,
) -> tuple[
    np.ndarray[Any, np.dtype[np.float64]],
    np.ndarray[Any, np.dtype[np.float64]],
]:
    """Return the continuous part of the classical rho(p_tr), p_tr / sqrt(m k_B T).

    The weight of each energy E = epsilon E_b is e^(-beta E) I(epsilon), where
    I(epsilon) is the dimensionless crossing time above the barrier and the
    half period below it. The trapped adsorbates form a delta function at zero,
    which is not included.
    """
    u0 = barrier_energy_ratio

    def trapped(epsilon: float) -> float:
        return np.exp(-u0 * epsilon) * ellipk(epsilon)

    def escaping(epsilon: float) -> float:
        return np.exp(-u0 * epsilon) * ellipk(1 / epsilon) / np.sqrt(epsilon)

    partition = quad(trapped, 0, 1, limit=500)[0] + quad(escaping, 1, np.inf)[0]

    epsilon = 1 + np.geomspace(1e-12, 20, 4000)
    p_tr = np.pi * np.sqrt(u0 / 2) * np.sqrt(epsilon) / ellipk(1 / epsilon)
    weight = escaping(epsilon) / partition  # type: ignore[arg-type]
    return p_tr, weight / np.gradient(p_tr, epsilon)


def _get_quantum_density(
    p_tr: np.ndarray[Any, np.dtype[np.float64]],
    weights: np.ndarray[Any, np.dtype[np.float64]],
) -> tuple[
    np.ndarray[Any, np.dtype[np.float64]],
    np.ndarray[Any, np.dtype[np.float64]],
]:
    """Return the contribution of each band to rho(p_tr) on a fine grid.

    The density of each band diverges at its maximum speed, so the density is
    broadened by a Gaussian of width BROADENING sqrt(m k_B T). Since p_tr is a
    magnitude, the density is reflected at p_tr = 0 before broadening.
    """
    edges = np.linspace(*P_RANGE, N_GRID + 1)
    width = edges[1] - edges[0]
    rho = np.array(
        [
            np.histogram(p_band, bins=edges, weights=w_band)[0] / width
            for p_band, w_band in zip(p_tr, weights, strict=True)
        ],
    )
    rho = gaussian_filter1d(rho, BROADENING / width, axis=1, mode="reflect")
    return 0.5 * (edges[1:] + edges[:-1]), rho


def _plot_translational_momentum_distribution(
    system: PeriodicSystem1d,
    temperature: float,
    name: str,
) -> None:
    p_quantum, weights = _get_quantum_translational_momentum(system, temperature)
    kbt = Boltzmann * temperature
    p_classical, rho_classical = _get_classical_translational_momentum(
        system.barrier_energy / kbt,
    )

    fig, ax = get_thesis_figure()
    # The contribution of each band is stacked on the bands above it in
    # energy, with alternating colours to distinguish neighbouring bands
    p_grid, rho_bands = _get_quantum_density(p_quantum, weights)
    rho_stacked = np.cumsum(rho_bands[::-1], axis=0)[::-1]
    rho_below = np.zeros_like(p_grid)
    for band in reversed(range(rho_stacked.shape[0])):
        rho_total = rho_stacked[band]
        color = CAM_BLUE.warm if band % 2 == 0 else CAM_BLUE.base
        # Each band is a fill of N_GRID points, which is slow to render as a
        # vector, so the fills are rasterized
        ax.fill_between(
            p_grid,
            rho_below,
            rho_total,
            color=color,
            lw=0,
            rasterized=True,
        )
        rho_below = rho_total
    # The quantum key is split between the two alternating band colours
    quantum_patch = (Patch(color=CAM_BLUE.warm), Patch(color=CAM_BLUE.base))

    (line,) = ax.plot(p_classical, rho_classical, color=CAM_BLUE.dark)
    line.set_linestyle("--")
    line.set_label("classical")

    # The weight close to zero is far taller than the continuous part, so
    # the axis is cut off to show the shape of the continuous part
    ax.set_ylim(0, 1.8 * float(np.max(rho_classical)))
    ax.set_xlim(*P_RANGE)

    ax.set_xlabel(r"$|p_\mathrm{tr}| / \sqrt{m k_B T}$")
    ax.set_ylabel(r"$\rho(|p_\mathrm{tr}|)$")
    ax.legend(
        handles=[quantum_patch, line],
        labels=["quantum", "classical"],
        handler_map={tuple: HandlerTuple(ndivide=None, pad=0)},
        loc="upper right",
    )
    fig.savefig(
        f"scripts/thesis/translational_momentum_distribution.{name}.pdf",
        dpi=1000,
    )


def _get_quantum_translational_isf(
    system: PeriodicSystem1d,
    temperature: float,
    scaled_time: np.ndarray[Any, np.dtype[np.float64]],
) -> np.ndarray[Any, np.dtype[np.float64]]:
    """Return the translational ISF against dk t sqrt(k_B T / 2 m).

    With p_tr measured in units of sqrt(m k_B T), the phase of each state is
    dk t p_tr / m = sqrt(2) s p_tr, where s = dk t sqrt(k_B T / 2 m).
    """
    p_tr, weights = _get_quantum_translational_momentum(system, temperature)
    # The momenta are binned finely enough that the phase error within a
    # bin is negligible over the times of interest
    counts, edges = np.histogram(p_tr, bins=40000, range=(0, 8), weights=weights)
    p_centres = 0.5 * (edges[1:] + edges[:-1])
    return np.cos(np.sqrt(2) * np.outer(scaled_time, p_centres)) @ counts


def _get_classical_translational_isf(
    barrier_energy_ratio: float,
    scaled_time: np.ndarray[Any, np.dtype[np.float64]],
) -> np.ndarray[Any, np.dtype[np.float64]]:
    """Return the exact classical translational ISF against dk t sqrt(k_B T / 2 m).

    The weight of each energy E = epsilon E_b is e^(-beta E) I(epsilon), and
    the trapped adsorbates with epsilon < 1 contribute a constant 1 - A.
    """
    u0 = barrier_energy_ratio

    def escaping(epsilon: float) -> float:
        return np.exp(-u0 * epsilon) * ellipk(1 / epsilon) / np.sqrt(epsilon)

    def p_tr(epsilon: float) -> float:
        return np.pi * np.sqrt(u0 / 2) * np.sqrt(epsilon) / ellipk(1 / epsilon)

    trapped = quad(lambda e: np.exp(-u0 * e) * ellipk(e), 0, 1, limit=500)[0]
    partition = trapped + quad(escaping, 1, np.inf, limit=500)[0]
    return np.array(
        [
            trapped / partition
            + quad(
                lambda e, a=a: escaping(e) * np.cos(np.sqrt(2) * a * p_tr(e)),
                1,
                np.inf,
                limit=500,
            )[0]
            / partition
            for a in scaled_time
        ],
    )


def _plot_translational_isf() -> None:
    scaled_time = np.linspace(0, 4, 400)

    # Each adsorbate is compared with the classical limit on its own surface,
    # shown dashed in the same colour
    fig, ax = get_fancy_figure()
    handles = []
    for label, system, temperature, color in (
        ("xenon", XENON_PLATINUM_SYSTEM_1D, XENON_PLATINUM_TEMPERATURE, CAM_BLUE.warm),
        (
            "hydrogen",
            HYDROGEN_PLATINUM_SYSTEM_1D,
            HYDROGEN_PLATINUM_TEMPERATURE,
            CAM_BLUE.dark,
        ),
    ):
        (quantum,) = ax.plot(
            scaled_time,
            _get_quantum_translational_isf(system, temperature, scaled_time),
            color=color,
            label=label,
        )
        (classical,) = ax.plot(
            scaled_time,
            _get_classical_translational_isf(
                system.barrier_energy / (Boltzmann * temperature),
                scaled_time,
            ),
            color=color,
            label=f"{label}, classical",
        )
        classical.set_linestyle("--")
        handles += [quantum, classical]

    ax.set_xlim(0, 4)
    ax.set_ylim(0.88, 1.012)
    ax.set_xlabel(r"$\Delta k \, t \sqrt{k_B T / 2m}$")
    ax.set_ylabel(r"$I_\mathrm{tr}(\Delta k, t)$")
    ax.legend(handles=handles, loc="upper right", ncol=2)
    fig.savefig("scripts/thesis/translational_isf.pdf")


if __name__ == "__main__":
    _plot_translational_momentum_distribution(
        XENON_PLATINUM_SYSTEM_1D,
        XENON_PLATINUM_TEMPERATURE,
        "xenon",
    )
    _plot_translational_momentum_distribution(
        HYDROGEN_PLATINUM_SYSTEM_1D,
        HYDROGEN_PLATINUM_TEMPERATURE,
        "hydrogen",
    )
    _plot_translational_isf()
