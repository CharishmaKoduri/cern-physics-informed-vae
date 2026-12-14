"""Relativistic kinematics helpers and physically motivated feature checks."""
from __future__ import annotations
import numpy as np


def four_vector(pt, eta, phi, mass):
    pt, eta, phi, mass = np.broadcast_arrays(pt, eta, phi, mass)
    px = pt * np.cos(phi)
    py = pt * np.sin(phi)
    pz = pt * np.sinh(eta)
    energy = np.sqrt(
        np.maximum(
            px *
            px +
            py *
            py +
            pz *
            pz +
            mass *
            mass,
            0.0))
    return np.stack([energy, px, py, pz], axis=-1)


def invariant_mass(p4):
    p4 = np.asarray(p4, dtype=float)
    if p4.shape[-1] != 4:
        raise ValueError("Four-vector order must be (E, px, py, pz).")
    m2 = p4[..., 0]**2 - np.sum(p4[..., 1:]**2, axis=-1)
    return np.sqrt(np.maximum(m2, 0.0))


def delta_phi(phi1, phi2):
    return np.arctan2(np.sin(np.asarray(phi1) - np.asarray(phi2)),
                      np.cos(np.asarray(phi1) - np.asarray(phi2)))


def delta_r(eta1, phi1, eta2, phi2):
    return np.sqrt((np.asarray(eta1) - np.asarray(eta2))
                   ** 2 + delta_phi(phi1, phi2)**2)


def transverse_sphericity(pt, phi):
    """2D transverse sphericity, 2 * smaller eigenvalue of normalized tensor."""
    pt, phi = np.asarray(pt, float), np.asarray(phi, float)
    if pt.shape != phi.shape:
        raise ValueError("pt and phi must have identical shapes.")
    px, py = pt * np.cos(phi), pt * np.sin(phi)
    denom = np.sum(pt * pt, axis=-1)
    xx = np.sum(px * px, axis=-1)
    yy = np.sum(py * py, axis=-1)
    xy = np.sum(px * py, axis=-1)
    disc = np.sqrt(np.maximum((xx - yy)**2 + 4 * xy * xy, 0))
    small = np.divide(xx + yy - disc, 2 * denom,
                      out=np.zeros_like(denom), where=denom > 0)
    return 2 * np.clip(small, 0, 0.5)


def apply_kinematic_cuts(pt, eta, min_pt=20.0, max_abs_eta=2.5):
    pt, eta = np.asarray(pt), np.asarray(eta)
    if pt.shape != eta.shape:
        raise ValueError("pt and eta shapes must match.")
    return (pt >= min_pt) & (np.abs(eta) <= max_abs_eta)
