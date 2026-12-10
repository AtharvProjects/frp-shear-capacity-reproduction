"""Unfitted FRP contribution benchmarks used for the comparison in §7.7."""

import numpy as np
import pandas as pd

from .validation import metrics


def design_predictions(frame):
    # ACI 440.2R-17 §11.4, nominal V_f with beam d used as d_fv.
    modulus_mpa = frame.Ef * 1000
    rupture_strain = frame.ffu / modulus_mpa
    angle = np.deg2rad(frame.alpha)
    direction = np.sin(angle) + np.cos(angle)
    flex_effective_depth = frame.d
    active_bond_length = 23300 / (frame.tf * modulus_mpa)**.58
    k1 = (frame.fc / 27)**(2 / 3)
    bonded_sides_multiplier = np.where(frame.config.eq("SB"), 2, 1)
    k2 = np.maximum(1 - bonded_sides_multiplier * active_bond_length / flex_effective_depth, 0)
    cap = np.minimum(.004, .75 * rupture_strain)
    wrapped = frame.config.eq("FW")
    aci_strain = np.where(wrapped, cap, np.minimum(cap, k1 * k2 * active_bond_length / 11900))
    area_over_spacing = 2 * frame.tf * frame.ratio
    technology = modulus_mpa * area_over_spacing * flex_effective_depth * direction / 1000

    # fib Bulletin 14 effective-strain approach, nominal CFRP form, theta = 45°.
    # FRP family and anchorage are unavailable consistently between databases.
    fiber_ratio = frame.rhof / 100
    stiffness = frame.fc**(2 / 3) / (frame.Ef * fiber_ratio)
    strain_rupture = .17 * stiffness**.30 * rupture_strain
    strain_debond = .00065 * stiffness**.56
    fib_strain = np.where(wrapped, strain_rupture, np.minimum(strain_rupture, strain_debond))
    fib = .9 * fib_strain * modulus_mpa * fiber_ratio * frame.bw * frame.d * direction / 1000
    return frame[["record_id", "vf"]].assign(ACI_440_2R_17=technology * aci_strain, fib_Bulletin_14=fib)


def score_design(predictions, design):
    # Each method is evaluated on exactly the same specimens for a regime/subset.
    cases = predictions[["regime", "subset", "record_id"]].drop_duplicates()
    cases = cases.merge(design, on="record_id", validate="many_to_one")
    rows = []
    for (regime, subset), part in cases.groupby(["regime", "subset"], sort=False):
        for name in ["ACI_440_2R_17", "fib_Bulletin_14"]:
            rows.append({"regime": regime, "subset": subset, "model": name, **metrics(part.vf, part[name])})
    return pd.DataFrame(rows)
