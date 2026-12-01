import numpy as np
from scipy.constants import Boltzmann, electron_volt
from scipy.optimize import curve_fit

from coherent_rates.util import (
    CAM_BLUE,
    get_thesis_figure,
)

# The polarisation of the specular 3He beam from Ni(111), measured by David Ward
# and Anton Tamtogl (operators djw77/at677) on 25-27 June 2014, with the beam
# energy varied through the nozzle temperature. The scans are
# SpinEcho/Spinecho2Icon/data/polarisation/dy011157-dy011187 on the Surface
# Physics SharePoint (psu = 'norm', sample at ~103 K); Fig. 5 of F. Birks,
# MoBSTer, summer project report (2020) shows the same data. Each entry is
# (scan, nozzle temperature / K, peak polarisation magnitude |P| of the scan).
measured_polarization = [
    ("dy011157", 20.0, 0.510),
    ("dy011158", 20.0, 0.535),
    ("dy011159", 40.0, 0.512),
    ("dy011160", 40.0, 0.504),
    ("dy011161", 40.0, 0.500),
    ("dy011162", 61.0, 0.285),
    ("dy011163", 61.0, 0.285),
    ("dy011165", 61.0, 0.306),
    ("dy011166", 30.0, 0.575),
    ("dy011167", 30.0, 0.593),
    ("dy011168", 30.0, 0.590),
    ("dy011169", 50.0, 0.373),
    ("dy011170", 50.0, 0.412),
    ("dy011171", 50.0, 0.407),
    ("dy011172", 35.0, 0.627),
    ("dy011173", 35.0, 0.555),
    ("dy011174", 35.0, 0.560),
    ("dy011175", 80.0, 0.184),
    ("dy011176", 80.0, 0.177),
    ("dy011177", 80.0, 0.182),
    ("dy011178", 100.0, 0.141),
    ("dy011179", 100.0, 0.107),
    ("dy011180", 100.0, 0.125),
    ("dy011181", 150.2, 0.066),
    ("dy011182", 149.6, 0.054),
    ("dy011183", 150.1, 0.056),
    ("dy011184", 125.3, 0.086),
    ("dy011185", 125.0, 0.088),
    ("dy011186", 124.7, 0.072),
    ("dy011187", 125.0, 0.083),
]

# The energy of a supersonic beam is 5/2 k_B T of the nozzle. The energy stored
# in the scans (meas.beam.E0) was not updated at 100 and 125 K, so it is not used.
nozzle_temperature = np.asarray([x[1] for x in measured_polarization])
energy_mev = 2.5 * Boltzmann * nozzle_temperature / (electron_volt * 1e-3)
polarization_efficiency = np.asarray([x[2] for x in measured_polarization])

# The mean and spread of the repeated scans at each nozzle temperature
groups = np.round(nozzle_temperature / 5) * 5
group_energy = np.array([energy_mev[groups == g].mean() for g in np.unique(groups)])
group_mean = np.array(
    [polarization_efficiency[groups == g].mean() for g in np.unique(groups)],
)
group_std = np.array(
    [polarization_efficiency[groups == g].std(ddof=1) for g in np.unique(groups)],
)


fig, ax = get_thesis_figure()
ax.errorbar(
    group_energy,
    group_mean,
    yerr=group_std,
    marker="x",
    color=CAM_BLUE.warm,
    linestyle="",
    capsize=2,
    label="Measured",
)
ax.set_xlabel(r"Outgoing Energy / $\mathrm{meV}$")
ax.set_ylabel(r"Polarization")
ax.set_xlim(0, 35)
ax.set_ylim(0, 1)


def lorentzian(
    x: np.ndarray,
    x0: float,
    gamma: float,
    a: float,
    d: float = 0,
) -> np.ndarray:
    return a * (gamma**2 / ((x - x0) ** 2 + gamma**2)) + d


def gaussian(
    x: np.ndarray,
    x_0: float,
    gamma: float,
    a: float,
) -> np.ndarray:
    return a * np.exp(-np.abs(x - x_0) / gamma)


def polarization_efficiency_model(
    x: np.ndarray,
    x0: float,
    gamma: float,
    a: float,
) -> np.ndarray:
    return np.where(x > 0, gaussian(x, x0, gamma, a), 0)


popt, pcov = curve_fit(
    polarization_efficiency_model,
    energy_mev,
    polarization_efficiency,
    p0=[8.0, 10.0, 0.5],
)
x_fit = np.linspace(0, 40, 1000)
y_fit = gaussian(x_fit, *popt)
ax.plot(
    x_fit,
    y_fit,
    linestyle="--",
    color=CAM_BLUE.dark,
    label="Fit",
)
legend = ax.legend(
    frameon=False,
    loc="upper right",
    fontsize=9,
)
legend.get_frame().set_alpha(0)
print(popt)  # noqa: T201

fig.savefig("scripts/thesis/polarization_efficiency.pdf")
