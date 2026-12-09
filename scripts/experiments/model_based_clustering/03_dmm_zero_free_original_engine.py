#!/usr/bin/env python3
"""
Finite Mixture of Dirichlet-Multinomial Distributions (DMM) Comparison
for the CRLA School-Proficiency Project.

Purpose:
    Evaluates whether a model-based finite mixture of Dirichlet-multinomial
    distributions (G = 1..5) applied directly to original five-category school
    proficiency count vectors identifies defensible latent components compared
    against the existing Hellinger K-Means (K = 2) descriptive partition.

Notes:
- Exploratory and descriptive analysis only.
- Does not modify existing scripts, datasets, or outputs.
- Handles sampling zeros directly via the Dirichlet-multinomial likelihood
      without pseudocount replacement or compositional transformations.
"""

from __future__ import annotations

import argparse
import datetime as dt
import itertools
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import digamma, gammaln, logsumexp
from scipy.stats import chi2_contingency
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.model_selection import KFold, StratifiedKFold

# ---------------------------------------------------------------------------
# Constants & Canonical Band Metadata
# ---------------------------------------------------------------------------

BAND_KEYS: List[str] = [
    "low_emerging",
    "high_emerging",
    "developing",
    "transitioning",
    "at_grade_level",
]

BAND_LABELS: List[str] = [
    "Low Emerging",
    "High Emerging",
    "Developing",
    "Transitioning",
    "At Grade Level",
]

KNOWN_PERCENT_COLS: List[str] = [
    "school_low_emerging_percent",
    "school_high_emerging_percent",
    "school_developing_percent",
    "school_transitioning_percent",
    "school_at_grade_level_percent",
]

EXPECTED_TOTAL_SCHOOLS = 6121
EXPECTED_ELIGIBLE_SCHOOLS = 5841
EXPECTED_EXCLUDED_SCHOOLS = 280


# ---------------------------------------------------------------------------
# Data Structures for Fit Diagnostics
# ---------------------------------------------------------------------------


@dataclass
class EMRunResult:
    """Stores results and convergence diagnostics for one EM initialization."""

    init_id: int
    init_strategy: str
    G: int
    converged: bool
    n_iter: int
    log_likelihood: float
    pi: np.ndarray
    alpha: np.ndarray
    tau: np.ndarray
    monotone_violations: int
    max_ll_drop: float
    degenerate: bool
    boundary_hit: bool
    status: str
    ll_history: List[float] = field(default_factory=list)


@dataclass
class FittedDMMModel:
    """Stores the selected best fit and stability diagnostics for a given G."""

    G: int
    n_schools: int
    n_categories: int
    n_params: int
    best_run: EMRunResult
    all_runs: List[EMRunResult]
    bic: float
    icl: float
    classification_entropy: float
    mean_entropy: float
    normalized_entropy: float
    avg_max_posterior: float
    min_max_posterior: float
    max_max_posterior: float
    overall_min_posterior: float
    overall_max_posterior: float
    effective_sizes: np.ndarray
    hard_counts: np.ndarray
    hard_labels: np.ndarray  # 1-based labels (1..G)
    n_total_runs: int
    n_converged_runs: int
    n_valid_runs: int
    n_degenerate_runs: int
    n_boundary_runs: int
    runs_within_1_ll: int
    mean_pairwise_ari: float
    sd_pairwise_ari: float
    min_pairwise_ari: float
    max_pairwise_ari: float
    warnings: List[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Fast Integer-Indexed Dirichlet-Multinomial Likelihood & M-Step Math
# ---------------------------------------------------------------------------


def _build_count_grids(
    X: np.ndarray, n: np.ndarray
) -> Tuple[List[np.ndarray], np.ndarray]:
    """
    Precompute 1D integer grids [0, 1, ..., max_count] per category and for n
    so gammaln/digamma are evaluated once per distinct integer count rather than
    repeated across thousands of schools.
    """
    x_grids = [
        np.arange(int(np.max(X[:, j])) + 1, dtype=np.float64)
        for j in range(X.shape[1])
    ]
    n_grid = np.arange(int(np.max(n)) + 1, dtype=np.float64)
    return x_grids, n_grid


def dm_logpmf_component(
    X: np.ndarray,
    n: np.ndarray,
    alpha: np.ndarray,
    multinomial_const: Optional[np.ndarray] = None,
    x_grids: Optional[List[np.ndarray]] = None,
    n_grid: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Compute log P(x_i | alpha) for all schools i under one Dirichlet-multinomial
    component parameter vector alpha (length K, strictly positive).

    Formula:
        log P(x_i | alpha) = log(n_i!) - sum_j log(x_ij!)
                             + log Gamma(A) - log Gamma(A + n_i)
                             + sum_j [log Gamma(alpha_j + x_ij) - log Gamma(alpha_j)]
        where A = sum_j alpha_j.

    Sampling zeros (x_ij = 0) yield log Gamma(alpha_j + 0) - log Gamma(alpha_j) = 0
    and require no pseudocount adjustment.
    """
    alpha = np.asarray(alpha, dtype=np.float64)
    if np.any(~np.isfinite(alpha)) or np.any(alpha <= 0.0):
        raise ValueError(
            f"Dirichlet parameters must be finite and strictly positive; got {alpha}"
        )

    if multinomial_const is None:
        multinomial_const = gammaln(n + 1.0) - np.sum(gammaln(X + 1.0), axis=1)

    if x_grids is None or n_grid is None:
        x_grids, n_grid = _build_count_grids(X, n)

    A = float(np.sum(alpha))
    n_lookup = gammaln(A) - gammaln(A + n_grid)
    total_term = multinomial_const + n_lookup[n]

    for j in range(X.shape[1]):
        aj = float(alpha[j])
        cat_lookup = gammaln(aj + x_grids[j]) - math.lgamma(aj)
        total_term = total_term + cat_lookup[X[:, j]]

    return total_term


def dm_logpmf_matrix(
    X: np.ndarray,
    n: np.ndarray,
    alpha_matrix: np.ndarray,
    multinomial_const: Optional[np.ndarray] = None,
    x_grids: Optional[List[np.ndarray]] = None,
    n_grid: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute (N, G) matrix of component log-probabilities log P(x_i | alpha_g)."""
    if multinomial_const is None:
        multinomial_const = gammaln(n + 1.0) - np.sum(gammaln(X + 1.0), axis=1)
    if x_grids is None or n_grid is None:
        x_grids, n_grid = _build_count_grids(X, n)

    N = X.shape[0]
    G = alpha_matrix.shape[0]
    log_prob = np.empty((N, G), dtype=np.float64)
    for g in range(G):
        log_prob[:, g] = dm_logpmf_component(
            X, n, alpha_matrix[g], multinomial_const, x_grids, n_grid
        )
    return log_prob


def dm_marginal_loglik(
    X: np.ndarray,
    n: np.ndarray,
    pi: np.ndarray,
    alpha_matrix: np.ndarray,
) -> np.ndarray:
    """
    Compute marginal mixture log-likelihood log P(x_i) for each school i:
        log P(x_i) = logsumexp_g(log(pi_g) + log P(x_i | alpha_g))
    """
    log_comp = dm_logpmf_matrix(X, n, alpha_matrix)
    log_pi = np.log(np.maximum(pi, 1e-300))
    return logsumexp(log_comp + log_pi[None, :], axis=1)


def _weighted_dm_q_function(
    alpha: np.ndarray,
    X: np.ndarray,
    n: np.ndarray,
    weights: np.ndarray,
    x_grids: List[np.ndarray],
    n_grid: np.ndarray,
) -> float:
    """
    Compute the alpha-dependent part of the expected complete-data log-likelihood
    Q_g(alpha) = sum_i tau_ig [log Gamma(A) - log Gamma(A + n_i)
                               + sum_j (log Gamma(alpha_j + x_ij) - log Gamma(alpha_j))].
    """
    A = float(np.sum(alpha))
    n_lookup = gammaln(A) - gammaln(A + n_grid)
    val = float(np.dot(weights, n_lookup[n]))
    for j in range(X.shape[1]):
        aj = float(alpha[j])
        cat_lookup = gammaln(aj + x_grids[j]) - math.lgamma(aj)
        val += float(np.dot(weights, cat_lookup[X[:, j]]))
    return val


def _update_alpha_mstep(
    X: np.ndarray,
    n: np.ndarray,
    weights: np.ndarray,
    alpha_init: np.ndarray,
    x_grids: List[np.ndarray],
    n_grid: np.ndarray,
    alpha_min: float = 1e-5,
    alpha_max: float = 1e5,
    inner_max_iter: int = 12,
    inner_tol: float = 1e-7,
) -> Tuple[np.ndarray, bool]:
    """
    Maximize weighted Dirichlet-multinomial expected log-likelihood Q_g(alpha)
    with respect to strictly positive alpha_g.

    Uses Minka's Minorize-Maximize (MM) fixed-point iteration evaluated via
    exact integer count lookup tables, with a single Q_g monotonicity check and
    bounded L-BFGS-B fallback in log-parameter space if needed.
    """
    W_g = float(np.sum(weights))
    if W_g <= 1e-12:
        return alpha_init.copy(), True

    K = X.shape[1]
    alpha = np.clip(alpha_init.copy(), alpha_min, alpha_max)
    q_start = _weighted_dm_q_function(alpha, X, n, weights, x_grids, n_grid)
    mm_failed = False

    for _ in range(inner_max_iter):
        A = float(np.sum(alpha))
        denom_lookup = digamma(A + n_grid) - float(digamma(A))
        denom = float(np.dot(weights, denom_lookup[n]))
        if not np.isfinite(denom) or denom <= 1e-15:
            mm_failed = True
            break

        numer = np.empty(K, dtype=np.float64)
        for j in range(K):
            aj = float(alpha[j])
            num_lookup = digamma(aj + x_grids[j]) - float(digamma(aj))
            numer[j] = float(np.dot(weights, num_lookup[X[:, j]]))

        if np.any(~np.isfinite(numer)):
            mm_failed = True
            break

        alpha_cand = np.where(numer > 0.0, alpha * (numer / denom), alpha_min)
        alpha_cand = np.clip(alpha_cand, alpha_min, alpha_max)

        max_rel_change = float(np.max(np.abs(np.log(alpha_cand) - np.log(alpha))))
        alpha = alpha_cand
        if max_rel_change < inner_tol:
            break

    q_curr = _weighted_dm_q_function(alpha, X, n, weights, x_grids, n_grid)

    if mm_failed or not np.isfinite(q_curr) or q_curr < q_start - 1e-8:
        log_bounds = [(math.log(alpha_min), math.log(alpha_max))] * K
        theta0 = np.clip(np.log(alpha_init), math.log(alpha_min), math.log(alpha_max))

        def neg_q_and_grad(theta: np.ndarray) -> Tuple[float, np.ndarray]:
            a = np.exp(theta)
            A_val = float(np.sum(a))
            val = _weighted_dm_q_function(a, X, n, weights, x_grids, n_grid)
            psi_A_lookup = float(digamma(A_val)) - digamma(A_val + n_grid)
            grad_A_term = float(np.dot(weights, psi_A_lookup[n]))
            grad_a = np.empty(K, dtype=np.float64)
            for j in range(K):
                aj = float(a[j])
                psi_cat_lookup = digamma(aj + x_grids[j]) - float(digamma(aj))
                grad_a[j] = grad_A_term + float(np.dot(weights, psi_cat_lookup[X[:, j]]))
            grad_theta = a * grad_a
            return -val, -grad_theta

        res = minimize(
            neg_q_and_grad,
            theta0,
            method="L-BFGS-B",
            jac=True,
            bounds=log_bounds,
            options={"ftol": 1e-11, "gtol": 1e-7, "maxiter": 100},
        )
        alpha_opt = np.clip(np.exp(res.x), alpha_min, alpha_max)
        q_opt = _weighted_dm_q_function(alpha_opt, X, n, weights, x_grids, n_grid)
        if np.isfinite(q_opt) and (not np.isfinite(q_curr) or q_opt >= q_curr):
            alpha = alpha_opt

    boundary_hit = bool(
        np.any(alpha <= alpha_min * 1.05) or np.any(alpha >= alpha_max * 0.95)
    )
    return alpha, boundary_hit


# ---------------------------------------------------------------------------
# Initialization & EM Fitting
# ---------------------------------------------------------------------------


def _method_of_moments_alpha(
    X: np.ndarray,
    n: np.ndarray,
    weights: Optional[np.ndarray] = None,
    alpha_min: float = 1e-3,
    alpha_max: float = 200.0,
) -> np.ndarray:
    """
    Compute a positive method-of-moments starting value for Dirichlet alpha
    from weighted school proportions.
    """
    P = X / np.maximum(n[:, None], 1.0)
    if weights is None:
        w = np.ones(X.shape[0], dtype=np.float64) / X.shape[0]
    else:
        w_sum = float(np.sum(weights))
        if w_sum <= 1e-12:
            w = np.ones(X.shape[0], dtype=np.float64) / X.shape[0]
        else:
            w = weights / w_sum

    mean_p = np.dot(w, P)
    mean_p = np.clip(mean_p, 1e-3, 1.0)
    mean_p = mean_p / np.sum(mean_p)

    var_p = np.dot(w, (P - mean_p[None, :]) ** 2)
    mean_inv_n = float(np.dot(w, 1.0 / np.maximum(n, 1.0)))

    ratios = []
    for j in range(X.shape[1]):
        denom = var_p[j] - mean_p[j] * (1.0 - mean_p[j]) * mean_inv_n
        if denom > 1e-6:
            num = mean_p[j] * (1.0 - mean_p[j]) * (1.0 - mean_inv_n)
            if num > 0:
                ratios.append(num / denom)

    A_est = float(np.median(ratios)) if ratios else 10.0
    A_est = float(np.clip(A_est, 1.0, alpha_max))
    return np.clip(A_est * mean_p, alpha_min, alpha_max)


def _generate_initializations(
    X: np.ndarray,
    n: np.ndarray,
    G: int,
    n_init: int,
    rng: np.random.Generator,
    seed: int,
) -> List[Tuple[str, np.ndarray, np.ndarray]]:
    """
    Generate diverse, deterministic (pi_0, alpha_0) starting points for G components.
    Note: K-Means is used solely as an optional starting heuristic for EM,
    never for final DMM memberships.
    """
    N, K = X.shape
    P = X / np.maximum(n[:, None], 1.0)
    inits: List[Tuple[str, np.ndarray, np.ndarray]] = []

    if G == 1:
        alpha_mom = _method_of_moments_alpha(X, n)
        inits.append(("mom_single", np.array([1.0]), alpha_mom[None, :]))
        for idx in range(1, n_init):
            scale = float(np.exp(rng.uniform(math.log(0.5), math.log(100.0))))
            dir_mean = rng.dirichlet(np.ones(K))
            a0 = np.clip(scale * dir_mean, 1e-3, 500.0)
            inits.append((f"random_single_{idx}", np.array([1.0]), a0[None, :]))
        return inits

    for idx in range(n_init):
        if idx == 0:
            km = KMeans(n_clusters=G, n_init=5, random_state=int(seed + idx))
            labels = km.fit_predict(P)
            pi0 = np.empty(G, dtype=np.float64)
            alpha0 = np.empty((G, K), dtype=np.float64)
            for g in range(G):
                mask = labels == g
                if np.sum(mask) >= 2:
                    pi0[g] = float(np.mean(mask))
                    alpha0[g] = _method_of_moments_alpha(X[mask], n[mask])
                else:
                    pi0[g] = 1.0 / G
                    alpha0[g] = _method_of_moments_alpha(X, n) * rng.uniform(0.5, 1.5, size=K)
            pi0 = pi0 / np.sum(pi0)
            inits.append(("kmeans_props_mom", pi0, alpha0))

        elif idx < max(2, n_init // 3):
            km = KMeans(n_clusters=G, n_init=3, random_state=int(seed + 1000 + idx))
            labels = km.fit_predict(np.sqrt(P))
            pi0 = np.empty(G, dtype=np.float64)
            alpha0 = np.empty((G, K), dtype=np.float64)
            for g in range(G):
                mask = labels == g
                if np.sum(mask) >= 2:
                    base_a = _method_of_moments_alpha(X[mask], n[mask])
                    jitter = np.exp(rng.normal(0.0, 0.35, size=K))
                    alpha0[g] = np.clip(base_a * jitter, 1e-3, 500.0)
                    pi0[g] = float(np.mean(mask))
                else:
                    pi0[g] = 1.0 / G
                    alpha0[g] = np.clip(
                        rng.dirichlet(np.ones(K)) * rng.uniform(2.0, 40.0), 1e-3, 500.0
                    )
            pi0 = np.maximum(pi0, 1e-3)
            pi0 = pi0 / np.sum(pi0)
            inits.append((f"kmeans_hellinger_jitter_{idx}", pi0, alpha0))

        elif idx < max(3, (2 * n_init) // 3):
            chosen = rng.choice(N, size=G, replace=False)
            alpha0 = np.empty((G, K), dtype=np.float64)
            for g in range(G):
                proto = P[chosen[g]] + rng.uniform(0.005, 0.03, size=K)
                proto = proto / np.sum(proto)
                conc = float(np.exp(rng.uniform(math.log(2.0), math.log(80.0))))
                alpha0[g] = np.clip(conc * proto, 1e-3, 500.0)
            pi0 = rng.dirichlet(np.full(G, 4.0))
            inits.append((f"school_prototype_{idx}", pi0, alpha0))

        else:
            alpha0 = np.empty((G, K), dtype=np.float64)
            for g in range(G):
                comp = rng.dirichlet(np.full(K, 1.2))
                conc = float(np.exp(rng.uniform(math.log(1.5), math.log(100.0))))
                alpha0[g] = np.clip(conc * comp, 1e-3, 500.0)
            pi0 = rng.dirichlet(np.full(G, 3.0))
            inits.append((f"random_dirichlet_{idx}", pi0, alpha0))

    return inits


def _canonicalize_components(
    pi: np.ndarray,
    alpha: np.ndarray,
    tau: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Order mixture components deterministically by ascending model-implied
    At Grade Level mean share (alpha_{g, 4} / sum_j alpha_{g, j}), breaking ties
    lexicographically across Transitioning -> Low Emerging.
    """
    G = pi.shape[0]
    if G <= 1:
        return pi, alpha, tau
    means = alpha / np.sum(alpha, axis=1, keepdims=True)
    order = sorted(
        range(G),
        key=lambda g: (
            float(means[g, 4]),
            float(means[g, 3]),
            float(means[g, 2]),
            float(means[g, 1]),
            float(means[g, 0]),
        ),
    )
    order_arr = np.array(order, dtype=int)
    return pi[order_arr], alpha[order_arr], tau[:, order_arr]


def fit_single_em_run(
    X: np.ndarray,
    n: np.ndarray,
    multinomial_const: np.ndarray,
    x_grids: List[np.ndarray],
    n_grid: np.ndarray,
    pi_init: np.ndarray,
    alpha_init: np.ndarray,
    init_id: int,
    init_strategy: str,
    max_iter: int = 350,
    tol: float = 1e-6,
    min_weight: float = 1e-3,
    min_eff_size: float = 2.0,
    alpha_min: float = 1e-5,
    alpha_max: float = 1e5,
) -> EMRunResult:
    """
    Run one complete Expectation-Maximization trajectory for a G-component
    Dirichlet-multinomial mixture model.
    """
    N, K = X.shape
    G = pi_init.shape[0]
    pi = pi_init.copy().astype(np.float64)
    alpha = alpha_init.copy().astype(np.float64)

    ll_history: List[float] = []
    monotone_violations = 0
    max_ll_drop = 0.0
    converged = False
    boundary_any = False
    degenerate = False
    prev_ll = -np.inf
    tau = np.full((N, G), 1.0 / G, dtype=np.float64)

    for it in range(1, max_iter + 1):
        # -------------------------------------------------------------------
        # E-STEP:
        # Compute log joint density log(pi_g) + log P(x_i | alpha_g) for each
        # school i and component g, normalize via logsumexp to obtain posterior
        # responsibilities tau_ig, and sum log marginal likelihoods.
        # -------------------------------------------------------------------
        try:
            log_comp = dm_logpmf_matrix(
                X, n, alpha, multinomial_const, x_grids, n_grid
            )
        except ValueError:
            return EMRunResult(
                init_id=init_id,
                init_strategy=init_strategy,
                G=G,
                converged=False,
                n_iter=it,
                log_likelihood=float("-inf"),
                pi=pi,
                alpha=alpha,
                tau=tau,
                monotone_violations=monotone_violations,
                max_ll_drop=max_ll_drop,
                degenerate=True,
                boundary_hit=True,
                status="numerical_error",
                ll_history=ll_history,
            )

        log_pi = np.log(np.maximum(pi, 1e-300))
        log_joint = log_comp + log_pi[None, :]
        log_norm = logsumexp(log_joint, axis=1)
        curr_ll = float(np.sum(log_norm))

        if not np.isfinite(curr_ll):
            return EMRunResult(
                init_id=init_id,
                init_strategy=init_strategy,
                G=G,
                converged=False,
                n_iter=it,
                log_likelihood=float("-inf"),
                pi=pi,
                alpha=alpha,
                tau=tau,
                monotone_violations=monotone_violations,
                max_ll_drop=max_ll_drop,
                degenerate=True,
                boundary_hit=True,
                status="non_finite_ll",
                ll_history=ll_history,
            )

        tau = np.exp(log_joint - log_norm[:, None])
        tau = tau / np.sum(tau, axis=1, keepdims=True)
        ll_history.append(curr_ll)

        if it > 1:
            diff = curr_ll - prev_ll
            if diff < -1e-6:
                monotone_violations += 1
                max_ll_drop = max(max_ll_drop, -diff)

        # -------------------------------------------------------------------
        # M-STEP:
        # 1. Update mixture weights pi_g = (1/N) * sum_i tau_ig.
        # 2. Maximize responsibility-weighted Dirichlet-multinomial expected
        #    log-likelihood Q_g(alpha_g) for each component g.
        # -------------------------------------------------------------------
        eff_sizes = np.sum(tau, axis=0)
        pi_new = eff_sizes / float(N)

        if G > 1 and (
            np.any(pi_new < min_weight) or np.any(eff_sizes < min_eff_size)
        ):
            degenerate = True

        alpha_new = np.empty_like(alpha)
        iter_boundary = False
        for g in range(G):
            if eff_sizes[g] <= 1e-12:
                alpha_new[g] = alpha[g]
                iter_boundary = True
                degenerate = True
            else:
                a_g, b_hit = _update_alpha_mstep(
                    X=X,
                    n=n,
                    weights=tau[:, g],
                    alpha_init=alpha[g],
                    x_grids=x_grids,
                    n_grid=n_grid,
                    alpha_min=alpha_min,
                    alpha_max=alpha_max,
                )
                alpha_new[g] = a_g
                if b_hit:
                    iter_boundary = True

        boundary_any = boundary_any or iter_boundary
        max_param_step = float(
            np.max(np.abs(np.log(alpha_new) - np.log(alpha)))
        )
        ll_change = abs(curr_ll - prev_ll)

        pi = pi_new
        alpha = alpha_new
        prev_ll = curr_ll

        if it > 1 and ll_change < tol and (max_param_step < 1e-4 or ll_change < 1e-8):
            converged = True
            break

    # Final E-step at updated (pi, alpha) so responsibilities match final parameters
    log_comp = dm_logpmf_matrix(X, n, alpha, multinomial_const, x_grids, n_grid)
    log_pi = np.log(np.maximum(pi, 1e-300))
    log_joint = log_comp + log_pi[None, :]
    log_norm = logsumexp(log_joint, axis=1)
    final_ll = float(np.sum(log_norm))
    tau = np.exp(log_joint - log_norm[:, None])
    tau = tau / np.sum(tau, axis=1, keepdims=True)
    ll_history.append(final_ll)

    eff_sizes = np.sum(tau, axis=0)
    if G > 1 and (np.any(pi < min_weight) or np.any(eff_sizes < min_eff_size)):
        degenerate = True

    pi, alpha, tau = _canonicalize_components(pi, alpha, tau)

    if not converged:
        status = "max_iter_reached"
    elif degenerate:
        status = "converged_degenerate"
    elif boundary_any:
        status = "converged_boundary"
    else:
        status = "converged_valid"

    return EMRunResult(
        init_id=init_id,
        init_strategy=init_strategy,
        G=G,
        converged=converged,
        n_iter=len(ll_history) - 1,
        log_likelihood=final_ll,
        pi=pi,
        alpha=alpha,
        tau=tau,
        monotone_violations=monotone_violations,
        max_ll_drop=max_ll_drop,
        degenerate=degenerate,
        boundary_hit=boundary_any,
        status=status,
        ll_history=ll_history,
    )


def _em_worker_task(
    task: Tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        List[np.ndarray],
        np.ndarray,
        np.ndarray,
        np.ndarray,
        int,
        str,
        int,
        float,
        float,
        float,
    ]
) -> EMRunResult:
    """Top-level worker function for parallel EM restarts (Windows spawn-safe)."""
    (
        X,
        n,
        multinomial_const,
        x_grids,
        n_grid,
        pi0,
        alpha0,
        init_id,
        strategy,
        max_iter,
        tol,
        min_weight,
        min_eff_size,
    ) = task
    return fit_single_em_run(
        X=X,
        n=n,
        multinomial_const=multinomial_const,
        x_grids=x_grids,
        n_grid=n_grid,
        pi_init=pi0,
        alpha_init=alpha0,
        init_id=init_id,
        init_strategy=strategy,
        max_iter=max_iter,
        tol=tol,
        min_weight=min_weight,
        min_eff_size=min_eff_size,
    )


def _resolve_n_workers(n_jobs: int, n_tasks: int) -> int:
    if n_tasks <= 1 or n_jobs == 1:
        return 1
    cpu_cnt = os.cpu_count() or 1
    if n_jobs <= 0:
        return min(cpu_cnt, 8, n_tasks)
    return min(n_jobs, cpu_cnt, n_tasks)


def fit_dmm_for_G(
    X: np.ndarray,
    n: np.ndarray,
    G: int,
    n_init: int,
    seed: int,
    max_iter: int = 350,
    tol: float = 1e-6,
    min_weight: float = 1e-3,
    min_eff_size: float = 2.0,
    n_jobs: int = -1,
) -> FittedDMMModel:
    """
    Fit a G-component Dirichlet-multinomial mixture across `n_init` restarts,
    select the highest log-likelihood solution, compute BIC/ICL/posterior
    diagnostics, and evaluate run-to-run initialization stability.
    """
    N, K = X.shape
    multinomial_const = gammaln(n + 1.0) - np.sum(gammaln(X + 1.0), axis=1)
    x_grids, n_grid = _build_count_grids(X, n)
    rng = np.random.default_rng(seed + G * 10007)

    inits = _generate_initializations(
        X=X, n=n, G=G, n_init=n_init, rng=rng, seed=seed + G * 101
    )

    tasks = [
        (
            X,
            n,
            multinomial_const,
            x_grids,
            n_grid,
            pi0,
            alpha0,
            init_id,
            strategy,
            max_iter,
            tol,
            min_weight,
            min_eff_size,
        )
        for init_id, (strategy, pi0, alpha0) in enumerate(inits)
    ]

    workers = _resolve_n_workers(n_jobs, len(tasks))
    if workers > 1:
        try:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                runs = list(ex.map(_em_worker_task, tasks))
        except Exception:
            runs = [_em_worker_task(t) for t in tasks]
    else:
        runs = [_em_worker_task(t) for t in tasks]

    finite_runs = [r for r in runs if np.isfinite(r.log_likelihood)]
    if not finite_runs:
        raise RuntimeError(f"All {n_init} EM initializations failed for G={G}.")

    valid_runs = [r for r in finite_runs if r.converged and not r.degenerate]
    converged_runs = [r for r in finite_runs if r.converged]
    degenerate_runs = [r for r in finite_runs if r.degenerate]
    boundary_runs = [r for r in finite_runs if r.boundary_hit]

    candidate_pool = (
        valid_runs if valid_runs else (converged_runs if converged_runs else finite_runs)
    )
    best_run = max(candidate_pool, key=lambda r: r.log_likelihood)

    model_warnings: List[str] = []
    if not valid_runs:
        model_warnings.append(
            f"No strictly non-degenerate converged run for G={G}; selected best available ({best_run.status})."
        )
    if len(converged_runs) < n_init:
        model_warnings.append(
            f"{n_init - len(converged_runs)}/{n_init} initializations did not converge within max_iter={max_iter}."
        )
    if degenerate_runs:
        model_warnings.append(
            f"{len(degenerate_runs)}/{n_init} initializations exhibited degenerate component weights (<{min_weight}) or tiny effective size (<{min_eff_size})."
        )
    if boundary_runs:
        model_warnings.append(
            f"{len(boundary_runs)}/{n_init} initializations touched parameter bounds."
        )
    if best_run.monotone_violations > 0:
        model_warnings.append(
            f"Best run recorded {best_run.monotone_violations} minor log-likelihood decreases (max drop={best_run.max_ll_drop:.2e})."
        )

    best_ll = best_run.log_likelihood
    runs_within_1 = sum(1 for r in finite_runs if (best_ll - r.log_likelihood) <= 1.0)

    n_params = G * K + (G - 1)
    bic = -2.0 * best_ll + n_params * math.log(N)

    tau = best_run.tau
    safe_log_tau = np.where(tau > 0.0, np.log(np.maximum(tau, 1e-300)), 0.0)
    classification_entropy = float(-np.sum(tau * safe_log_tau))
    mean_entropy = classification_entropy / float(N)
    normalized_entropy = mean_entropy / math.log(G) if G > 1 else 0.0
    icl = bic + 2.0 * classification_entropy

    max_post = np.max(tau, axis=1)
    avg_max_posterior = float(np.mean(max_post))
    min_max_posterior = float(np.min(max_post))
    max_max_posterior = float(np.max(max_post))
    overall_min_posterior = float(np.min(tau))
    overall_max_posterior = float(np.max(tau))

    effective_sizes = np.sum(tau, axis=0)
    hard_labels = np.argmax(tau, axis=1) + 1
    hard_counts = np.array(
        [int(np.sum(hard_labels == g)) for g in range(1, G + 1)], dtype=int
    )

    stability_pool = converged_runs if len(converged_runs) >= 2 else finite_runs
    if G == 1:
        mean_ari, sd_ari, min_ari, max_ari = 1.0, 0.0, 1.0, 1.0
    elif len(stability_pool) < 2:
        mean_ari = sd_ari = min_ari = max_ari = float("nan")
    else:
        hard_list = [np.argmax(r.tau, axis=1) for r in stability_pool]
        aris = [
            float(adjusted_rand_score(hard_list[a], hard_list[b]))
            for a, b in itertools.combinations(range(len(hard_list)), 2)
        ]
        mean_ari = float(np.mean(aris))
        sd_ari = float(np.std(aris, ddof=1)) if len(aris) > 1 else 0.0
        min_ari = float(np.min(aris))
        max_ari = float(np.max(aris))

    return FittedDMMModel(
        G=G,
        n_schools=N,
        n_categories=K,
        n_params=n_params,
        best_run=best_run,
        all_runs=runs,
        bic=bic,
        icl=icl,
        classification_entropy=classification_entropy,
        mean_entropy=mean_entropy,
        normalized_entropy=normalized_entropy,
        avg_max_posterior=avg_max_posterior,
        min_max_posterior=min_max_posterior,
        max_max_posterior=max_max_posterior,
        overall_min_posterior=overall_min_posterior,
        overall_max_posterior=overall_max_posterior,
        effective_sizes=effective_sizes,
        hard_counts=hard_counts,
        hard_labels=hard_labels,
        n_total_runs=n_init,
        n_converged_runs=len(converged_runs),
        n_valid_runs=len(valid_runs),
        n_degenerate_runs=len(degenerate_runs),
        n_boundary_runs=len(boundary_runs),
        runs_within_1_ll=runs_within_1,
        mean_pairwise_ari=mean_ari,
        sd_pairwise_ari=sd_ari,
        min_pairwise_ari=min_ari,
        max_pairwise_ari=max_ari,
        warnings=model_warnings,
    )


# ---------------------------------------------------------------------------
# Column Detection, Validation & Optional Largest-Remainder Reconstruction
# ---------------------------------------------------------------------------


def detect_school_id_column(
    df: pd.DataFrame, explicit_col: Optional[str]
) -> Optional[str]:
    """
    Resolve the school ID column either from explicit CLI input or conservative
    exact name matching. Never invents nonexistent column names.
    """
    if explicit_col is not None:
        if explicit_col not in df.columns:
            raise ValueError(
                f"Specified --school-id-col '{explicit_col}' not found in dataset. "
                f"Available columns: {list(df.columns)}"
            )
        return explicit_col

    candidates = [
        "school_id",
        "deped_school_id",
        "beis_school_id",
        "schoolid",
        "school_code",
    ]
    lower_map = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand in lower_map:
            col = lower_map[cand]
            if df[col].notna().all() and df[col].nunique() == len(df):
                return col
    return None


def detect_count_columns(
    df: pd.DataFrame, explicit_cols: Optional[Sequence[str]]
) -> Optional[List[str]]:
    """
    Resolve the five original integer proficiency-band count columns.
1. If explicit_cols is supplied, validate presence and length=5.
2. Otherwise, attempt conservative pattern matching strictly for the five
       proficiency bands while explicitly excluding percentage columns and
       grade-language totals.
    """
    if explicit_cols is not None:
        cols = list(explicit_cols)
        if len(cols) != 5:
            raise ValueError(
                f"--count-cols requires exactly 5 columns in band order {BAND_LABELS}; got {len(cols)}."
            )
        missing = [c for c in cols if c not in df.columns]
        if missing:
            raise ValueError(
                f"Specified --count-cols not found in dataset: {missing}. "
                f"Available columns: {list(df.columns)}"
            )
        return cols

    forbidden_tokens = (
        "percent",
        "pct",
        "prop",
        "share",
        "rate",
        "grade_1",
        "grade_2",
        "grade_3",
        "grade1",
        "grade2",
        "grade3",
        "mother_tongue",
        "filipino",
        "english",
    )

    selected: List[str] = []
    for key in BAND_KEYS:
        patterns = {
            f"school_{key}_count",
            f"school_{key}_total",
            f"school_{key}_n",
            f"school_{key}_learners",
            f"school_{key}_students",
            f"{key}_count",
            f"{key}_total",
            f"{key}_n",
            f"n_{key}",
            f"count_{key}",
            f"school_{key}",
        }
        matches = []
        for col in df.columns:
            cl = col.lower().strip()
            if any(tok in cl for tok in forbidden_tokens):
                continue
            if cl in patterns:
                matches.append(col)
        if len(matches) == 1:
            selected.append(matches[0])
        else:
            return None

    if len(set(selected)) != 5:
        return None
    return selected


def reconstruct_counts_largest_remainder(
    df: pd.DataFrame,
    denom_col: str,
    percent_cols: Sequence[str] = KNOWN_PERCENT_COLS,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Optional experimental fallback: reconstruct approximate integer counts from
    the five proficiency percentage columns and n_test_takers using deterministic
    largest-remainder (Hamilton) allocation.

    Disabled by default; requires --allow-reconstructed-counts.
    """
    missing_pct = [c for c in percent_cols if c not in df.columns]
    if missing_pct:
        raise ValueError(
            f"Cannot reconstruct counts: missing percentage columns {missing_pct}."
        )

    pct_df = df[list(percent_cols)].copy()
    if pct_df.isna().any().any():
        n_na = int(pct_df.isna().any(axis=1).sum())
        raise ValueError(
            f"Percentage columns contain missing values in {n_na} rows; cannot reconstruct counts cleanly."
        )

    P_raw = pct_df.to_numpy(dtype=np.float64)
    if np.any(P_raw < -1e-6):
        raise ValueError("Percentage columns contain negative values.")
    P_raw = np.maximum(P_raw, 0.0)

    row_pct_sums = np.sum(P_raw, axis=1)
    if np.any((row_pct_sums < 98.0) | (row_pct_sums > 102.0)):
        bad = int(np.sum((row_pct_sums < 98.0) | (row_pct_sums > 102.0)))
        raise ValueError(
            f"{bad} rows have proficiency percentages summing outside [98, 102]; "
            f"min sum={np.min(row_pct_sums):.4f}, max sum={np.max(row_pct_sums):.4f}."
        )

    P_norm = P_raw / row_pct_sums[:, None]
    n_vec = np.round(df[denom_col].to_numpy(dtype=np.float64)).astype(np.int64)

    N, K = P_norm.shape
    exact_quotas = P_norm * n_vec[:, None]
    floors = np.floor(exact_quotas).astype(np.int64)
    remainders = exact_quotas - floors
    deficits = n_vec - np.sum(floors, axis=1)

    X_rec = floors.copy()
    for i in range(N):
        rem_units = int(deficits[i])
        if rem_units > 0:
            order = sorted(range(K), key=lambda j: (-float(remainders[i, j]), j))
            for j in order[:rem_units]:
                X_rec[i, j] += 1

    implied_pct = 100.0 * (X_rec / np.maximum(n_vec[:, None], 1))
    abs_pct_err = np.abs(implied_pct - P_raw)
    diag = {
        "reconstruction_method": "deterministic_largest_remainder_hamilton",
        "pct_row_sum_min": float(np.min(row_pct_sums)),
        "pct_row_sum_max": float(np.max(row_pct_sums)),
        "pct_row_sum_mae_from_100": float(np.mean(np.abs(row_pct_sums - 100.0))),
        "reconstructed_pct_mae": float(np.mean(abs_pct_err)),
        "reconstructed_pct_max_abs_err": float(np.max(abs_pct_err)),
        "rows_with_pct_diff_gt_0_1": int(np.sum(np.max(abs_pct_err, axis=1) > 0.1)),
    }
    return X_rec, diag


def load_and_validate_cohort(
    args: argparse.Namespace,
) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray, str, Dict[str, Any]]:
    """
    Load dataset, validate denominator and original count columns (or run
    explicitly enabled reconstruction), apply minimum denominator threshold,
    and return the clean analysis cohort.
    """
    csv_path = Path(args.data_csv)
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found at: {csv_path}")

    df_raw = pd.read_csv(csv_path)
    total_rows_raw = len(df_raw)

    if args.denom_col not in df_raw.columns:
        raise ValueError(
            f"Denominator column '{args.denom_col}' not found in {csv_path}. "
            f"Available columns: {list(df_raw.columns)}"
        )

    denom_na = int(df_raw[args.denom_col].isna().sum())
    if denom_na > 0:
        raise ValueError(
            f"Denominator column '{args.denom_col}' has {denom_na} missing values. "
            "Resolve missing denominators explicitly before running."
        )

    denom_vals = pd.to_numeric(df_raw[args.denom_col], errors="raise").to_numpy(
        dtype=np.float64
    )
    if np.any(denom_vals < 0) or not np.all(
        np.isclose(denom_vals, np.round(denom_vals), atol=1e-6)
    ):
        raise ValueError(
            f"Denominator column '{args.denom_col}' must contain non-negative integers."
        )
    n_all = np.round(denom_vals).astype(np.int64)

    id_col = detect_school_id_column(df_raw, args.school_id_col)
    if id_col is not None:
        if df_raw[id_col].isna().any():
            raise ValueError(f"School ID column '{id_col}' contains missing values.")
        if df_raw[id_col].nunique() != total_rows_raw:
            raise ValueError(
                f"School ID column '{id_col}' is not unique across all {total_rows_raw} rows "
                f"({df_raw[id_col].nunique()} unique values)."
            )
        school_ids_all = df_raw[id_col].astype(str).to_numpy()
        id_source = id_col
    else:
        school_ids_all = np.array(
            [f"row_{i}" for i in range(total_rows_raw)], dtype=str
        )
        id_source = "synthetic_row_index (no unique school ID column detected)"

    if args.region_col is not None:
        if args.region_col not in df_raw.columns:
            raise ValueError(
                f"Specified --region-col '{args.region_col}' not found in dataset. "
                f"Available columns: {list(df_raw.columns)}"
            )
        if df_raw[args.region_col].isna().any():
            n_reg_na = int(df_raw[args.region_col].isna().sum())
            raise ValueError(
                f"Region column '{args.region_col}' contains {n_reg_na} missing values."
            )

    detected_count_cols = detect_count_columns(df_raw, args.count_cols)
    meta: Dict[str, Any] = {
        "dataset_path": str(csv_path),
        "total_rows_raw": total_rows_raw,
        "denom_col": args.denom_col,
        "min_denom": int(args.min_denom),
        "school_id_col": id_source,
        "region_col": args.region_col,
        "sum_tolerance": int(args.sum_tol),
    }

    if detected_count_cols is not None:
        print(
            f"[INFO] Selected proficiency count columns: {detected_count_cols}",
            flush=True,
        )
        count_df = df_raw[detected_count_cols].copy()
        if count_df.isna().any().any():
            na_by_col = count_df.isna().sum().to_dict()
            raise ValueError(
                f"Selected count columns contain missing values: {na_by_col}"
            )

        X_float = count_df.apply(pd.to_numeric, errors="raise").to_numpy(
            dtype=np.float64
        )
        if np.any(X_float < 0):
            raise ValueError("Count columns contain negative values.")
        if not np.all(np.isclose(X_float, np.round(X_float), atol=1e-6)):
            raise ValueError(
                "Count columns contain non-integer values. "
                "Ensure exact integer count columns are provided rather than percentages."
            )

        X_all = np.round(X_float).astype(np.int64)
        row_sums = np.sum(X_all, axis=1)
        diffs = np.abs(row_sums - n_all)
        bad_mask = diffs > args.sum_tol
        if np.any(bad_mask):
            n_bad = int(np.sum(bad_mask))
            max_diff = int(np.max(diffs))
            sample_idx = np.where(bad_mask)[0][:5].tolist()
            raise ValueError(
                f"Row-wise sum of count columns {detected_count_cols} does not match "
                f"'{args.denom_col}' within tolerance {args.sum_tol} for {n_bad}/{total_rows_raw} rows "
                f"(max abs difference = {max_diff}, sample row indices = {sample_idx}). "
                "Verify that grade-language totals were not confused with proficiency-band counts."
            )

        meta["count_source_mode"] = "exact_original_counts"
        meta["count_columns_used"] = detected_count_cols
        meta["is_reconstructed_counts"] = False
    else:
        if not args.allow_reconstructed_counts:
            raise ValueError(
                "Could not find the five original integer proficiency-band count columns in "
                f"'{csv_path}'. The dataset provides percentage columns ({KNOWN_PERCENT_COLS}) and "
                f"'{args.denom_col}', which do not guarantee exact integer counts if percentages were rounded.\n"
                "Action required:\n"
                "  1. Pass the exact 5 count columns via --count-cols COL1 COL2 COL3 COL4 COL5 "
                "(ordered: Low Emerging, High Emerging, Developing, Transitioning, At Grade Level), OR\n"
                "  2. Pass --allow-reconstructed-counts to run an explicitly labeled exploratory "
                "analysis using deterministic largest-remainder reconstructed counts."
            )
        print(
            "[WARNING] --allow-reconstructed-counts enabled: reconstructing approximate integer counts "
            "from percentages via deterministic largest-remainder allocation. "
            "All outputs will be labeled as reconstructed-count exploratory analysis.",
            flush=True,
        )
        X_all, rec_diag = reconstruct_counts_largest_remainder(
            df=df_raw, denom_col=args.denom_col, percent_cols=KNOWN_PERCENT_COLS
        )
        meta["count_source_mode"] = "reconstructed_counts_exploratory"
        meta["count_columns_used"] = KNOWN_PERCENT_COLS
        meta["is_reconstructed_counts"] = True
        meta["reconstruction_diagnostics"] = rec_diag

    keep_mask = n_all >= args.min_denom
    n_denom_eligible = int(np.sum(keep_mask))
    n_denom_excluded = int(total_rows_raw - n_denom_eligible)

    cohort_notes: List[str] = []
    if total_rows_raw == EXPECTED_TOTAL_SCHOOLS and args.min_denom == 12:
        if (
            n_denom_eligible != EXPECTED_ELIGIBLE_SCHOOLS
            or n_denom_excluded != EXPECTED_EXCLUDED_SCHOOLS
        ):
            msg = (
                f"Cohort count discrepancy: expected {EXPECTED_ELIGIBLE_SCHOOLS} retained / "
                f"{EXPECTED_EXCLUDED_SCHOOLS} excluded for n >= 12 on {EXPECTED_TOTAL_SCHOOLS} schools, "
                f"but observed {n_denom_eligible} retained / {n_denom_excluded} excluded."
            )
            print(f"[WARNING] {msg}", flush=True)
            cohort_notes.append(msg)
        else:
            cohort_notes.append(
                f"Cohort filter n >= 12 matched reference counts: {n_denom_eligible} retained, {n_denom_excluded} excluded out of {total_rows_raw}."
            )
    else:
        msg = (
            f"Dataset has {total_rows_raw} total rows and min_denom={args.min_denom}, yielding "
            f"{n_denom_eligible} retained and {n_denom_excluded} excluded schools (reference benchmark is "
            f"{EXPECTED_ELIGIBLE_SCHOOLS}/{EXPECTED_TOTAL_SCHOOLS} at n >= 12)."
        )
        print(f"[INFO] {msg}", flush=True)
        cohort_notes.append(msg)

    df_cohort = df_raw.loc[keep_mask].copy().reset_index(drop=True)
    df_cohort["_school_id_resolved"] = school_ids_all[keep_mask]
    X_cohort = X_all[keep_mask]
    n_cohort = n_all[keep_mask]

    if args.exclude_zero_schools:
        has_zero_mask = np.any(X_cohort == 0, axis=1)
        zero_free_mask = ~has_zero_mask
        n_zero_excluded = int(np.sum(has_zero_mask))
        n_final_cohort = int(np.sum(zero_free_mask))
        n_total_excluded = int(total_rows_raw - n_final_cohort)

        df_cohort = df_cohort.loc[zero_free_mask].copy().reset_index(drop=True)
        X_cohort = X_cohort[zero_free_mask]
        n_cohort = n_cohort[zero_free_mask]

        zero_msg = (
            f"Zero-exclusion filter enabled: excluded {n_zero_excluded} schools with >= 1 zero "
            f"proficiency-band count from the {n_denom_eligible} denominator-eligible schools, "
            f"retaining {n_final_cohort} zero-free schools (total excluded: {n_total_excluded} "
            f"[{n_denom_excluded} by denominator threshold + {n_zero_excluded} by zero filter])."
        )
        print(f"[INFO] {zero_msg}", flush=True)
        cohort_notes.append(zero_msg)
    else:
        n_zero_excluded = 0
        n_final_cohort = n_denom_eligible
        n_total_excluded = n_denom_excluded

    meta["exclude_zero_schools"] = bool(args.exclude_zero_schools)
    meta["n_denom_eligible_schools"] = n_denom_eligible
    meta["n_excluded_by_denom"] = n_denom_excluded
    meta["n_zero_bearing_schools_in_denom_cohort"] = n_zero_excluded
    meta["n_excluded_by_zero_filter"] = n_zero_excluded
    meta["n_eligible_schools"] = n_final_cohort
    meta["n_excluded_schools"] = n_total_excluded
    meta["cohort_notes"] = cohort_notes

    return df_cohort, X_cohort, n_cohort, id_source, meta


# ---------------------------------------------------------------------------
# Cross-Validation
# ---------------------------------------------------------------------------


def run_cross_validation(
    X: np.ndarray,
    n: np.ndarray,
    df_cohort: pd.DataFrame,
    g_values: Sequence[int],
    n_folds: int,
    cv_n_init: int,
    seed: int,
    region_col: Optional[str],
    max_iter: int,
    tol: float,
    n_jobs: int = -1,
) -> Tuple[pd.DataFrame, str]:
    """
    Evaluate out-of-sample predictive log-likelihood per school across G values
    using 5-fold cross-validation (region-stratified if --region-col is supplied,
    otherwise shuffled K-fold explicitly labeled non_region_stratified).
    """
    if region_col is not None:
        regions = df_cohort[region_col].astype(str).to_numpy()
        min_region_count = int(pd.Series(regions).value_counts().min())
        if min_region_count < n_folds:
            raise ValueError(
                f"Cannot run {n_folds}-fold stratified CV on '{region_col}': "
                f"smallest region has only {min_region_count} schools."
            )
        splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        splits = list(splitter.split(X, regions))
        strat_mode = f"region_stratified ({region_col})"
    else:
        splitter = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
        splits = list(splitter.split(X))
        strat_mode = "non_region_stratified"

    records: List[Dict[str, Any]] = []
    for G in g_values:
        t_g = time.time()
        for fold_idx, (train_idx, test_idx) in enumerate(splits, start=1):
            X_tr, n_tr = X[train_idx], n[train_idx]
            X_te, n_te = X[test_idx], n[test_idx]

            fitted = fit_dmm_for_G(
                X=X_tr,
                n=n_tr,
                G=G,
                n_init=cv_n_init,
                seed=seed + fold_idx * 313,
                max_iter=max_iter,
                tol=tol,
                n_jobs=n_jobs,
            )

            te_loglik_vec = dm_marginal_loglik(
                X=X_te,
                n=n_te,
                pi=fitted.best_run.pi,
                alpha_matrix=fitted.best_run.alpha,
            )
            te_total = float(np.sum(te_loglik_vec))
            te_mean = float(np.mean(te_loglik_vec))
            tr_total = float(fitted.best_run.log_likelihood)
            tr_mean = tr_total / float(len(train_idx))

            records.append(
                {
                    "G": G,
                    "fold": fold_idx,
                    "stratification_mode": strat_mode,
                    "n_train": int(len(train_idx)),
                    "n_test": int(len(test_idx)),
                    "cv_n_init": int(cv_n_init),
                    "train_total_loglik": tr_total,
                    "train_mean_loglik_per_school": tr_mean,
                    "heldout_total_loglik": te_total,
                    "heldout_mean_loglik_per_school": te_mean,
                    "fit_status": fitted.best_run.status,
                    "n_converged_runs": int(fitted.n_converged_runs),
                    "n_degenerate_runs": int(fitted.n_degenerate_runs),
                }
            )
        g_fold_means = [
            r["heldout_mean_loglik_per_school"] for r in records if r["G"] == G
        ]
        print(
            f"  -> CV G={G} done ({time.time() - t_g:.1f}s): "
            f"mean held-out logL/school = {float(np.mean(g_fold_means)):.4f} "
            f"(SD = {float(np.std(g_fold_means, ddof=1)):.4f})",
            flush=True,
        )

    return pd.DataFrame(records), strat_mode


# ---------------------------------------------------------------------------
# Component Profiling, Baseline Comparison & Zero Diagnostics
# ---------------------------------------------------------------------------


def build_component_profiles(
    models: Dict[int, FittedDMMModel],
    X: np.ndarray,
    n: np.ndarray,
) -> pd.DataFrame:
    """
    Create detailed component profile table reporting both model-implied
    Dirichlet mean compositions (alpha_g / sum(alpha_g)) and empirical mean
    compositions among schools assigned to each component.
    """
    P_obs = 100.0 * (X / np.maximum(n[:, None], 1.0))
    rows: List[Dict[str, Any]] = []

    for G, model in sorted(models.items()):
        pi = model.best_run.pi
        alpha = model.best_run.alpha
        tau = model.best_run.tau
        hard = model.hard_labels

        for g_idx in range(G):
            comp_num = g_idx + 1
            a_g = alpha[g_idx]
            a_sum = float(np.sum(a_g))
            model_mean_pct = 100.0 * (a_g / a_sum)

            mask = hard == comp_num
            n_assigned = int(np.sum(mask))
            eff_size = float(model.effective_sizes[g_idx])

            if n_assigned > 0:
                mean_post_assigned = float(np.mean(tau[mask, g_idx]))
                emp_unweighted_pct = np.mean(P_obs[mask], axis=0)
                emp_pooled_pct = 100.0 * (
                    np.sum(X[mask], axis=0) / max(float(np.sum(n[mask])), 1.0)
                )
                n_sub = n[mask]
                med_denom = float(np.median(n_sub))
                q25_denom = float(np.percentile(n_sub, 25))
                q75_denom = float(np.percentile(n_sub, 75))
                iqr_denom = q75_denom - q25_denom
                mean_denom = float(np.mean(n_sub))
                min_denom = int(np.min(n_sub))
                max_denom = int(np.max(n_sub))
            else:
                mean_post_assigned = float("nan")
                emp_unweighted_pct = np.full(5, np.nan)
                emp_pooled_pct = np.full(5, np.nan)
                med_denom = q25_denom = q75_denom = iqr_denom = mean_denom = float("nan")
                min_denom = max_denom = -1

            row: Dict[str, Any] = {
                "G": G,
                "component": f"Component {comp_num}",
                "component_index": comp_num,
                "mixture_weight": float(pi[g_idx]),
                "mixture_weight_pct": float(100.0 * pi[g_idx]),
                "effective_component_size": eff_size,
                "hard_assigned_schools": n_assigned,
                "hard_assigned_pct": float(100.0 * n_assigned / model.n_schools),
                "mean_posterior_among_assigned": mean_post_assigned,
                "alpha_precision_sum": a_sum,
            }
            for j, key in enumerate(BAND_KEYS):
                row[f"alpha_{key}"] = float(a_g[j])
            for j, key in enumerate(BAND_KEYS):
                row[f"model_implied_mean_pct_{key}"] = float(model_mean_pct[j])
            for j, key in enumerate(BAND_KEYS):
                row[f"empirical_school_mean_pct_{key}"] = float(emp_unweighted_pct[j])
            for j, key in enumerate(BAND_KEYS):
                row[f"empirical_pooled_pct_{key}"] = float(emp_pooled_pct[j])

            row.update(
                {
                    "denom_median": med_denom,
                    "denom_q25": q25_denom,
                    "denom_q75": q75_denom,
                    "denom_iqr": iqr_denom,
                    "denom_mean": mean_denom,
                    "denom_min": min_denom,
                    "denom_max": max_denom,
                }
            )
            rows.append(row)

    return pd.DataFrame(rows)


def _cramers_v_and_chi2(
    labels: np.ndarray, binary_indicator: np.ndarray
) -> Tuple[float, float, int, float]:
    """
    Compute chi-square statistic, p-value, degrees of freedom, and Cramers V
    between discrete group labels and a binary indicator.
    """
    ct = pd.crosstab(labels, binary_indicator)
    if ct.shape[0] < 2 or ct.shape[1] < 2:
        return float("nan"), float("nan"), 0, float("nan")
    chi2, pval, dof, _ = chi2_contingency(ct.to_numpy())
    n_obs = float(ct.to_numpy().sum())
    min_dim = min(ct.shape[0] - 1, ct.shape[1] - 1)
    cramers_v = (
        math.sqrt(chi2 / (n_obs * min_dim))
        if (n_obs > 0 and min_dim > 0)
        else float("nan")
    )
    return float(chi2), float(pval), int(dof), float(cramers_v)


def build_zero_diagnostics(
    models: Dict[int, FittedDMMModel],
    X: np.ndarray,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Evaluate category-level and school-level zero prevalence across the cohort
    and assess associations with DMM component assignments via Cramers V and
    chi-square tests.
    """
    N, K = X.shape
    zero_mask = X == 0
    any_zero = np.any(zero_mask, axis=1)

    summary_stats = {
        "total_cells": int(N * K),
        "total_zero_cells": int(np.sum(zero_mask)),
        "total_zero_cell_pct": float(100.0 * np.sum(zero_mask) / (N * K)),
        "schools_with_any_zero": int(np.sum(any_zero)),
        "schools_with_any_zero_pct": float(100.0 * np.mean(any_zero)),
        "band_zero_counts": {
            BAND_LABELS[j]: int(np.sum(zero_mask[:, j])) for j in range(K)
        },
        "band_zero_pcts": {
            BAND_LABELS[j]: float(100.0 * np.mean(zero_mask[:, j])) for j in range(K)
        },
    }

    rows: List[Dict[str, Any]] = []
    for j in range(K):
        rows.append(
            {
                "G": 0,
                "scope": "cohort_overall",
                "band_key": BAND_KEYS[j],
                "band_label": BAND_LABELS[j],
                "zero_schools": int(np.sum(zero_mask[:, j])),
                "total_schools": int(N),
                "zero_prevalence_pct": float(100.0 * np.mean(zero_mask[:, j])),
                "chi2_stat": float("nan"),
                "chi2_dof": 0,
                "chi2_pvalue": float("nan"),
                "cramers_v": float("nan"),
                "component_zero_prevalence_breakdown": "All eligible schools",
            }
        )
    rows.append(
        {
            "G": 0,
            "scope": "cohort_overall",
            "band_key": "any_zero",
            "band_label": "At Least One Zero Category",
            "zero_schools": int(np.sum(any_zero)),
            "total_schools": int(N),
            "zero_prevalence_pct": float(100.0 * np.mean(any_zero)),
            "chi2_stat": float("nan"),
            "chi2_dof": 0,
            "chi2_pvalue": float("nan"),
            "cramers_v": float("nan"),
            "component_zero_prevalence_breakdown": "All eligible schools",
        }
    )

    for G, model in sorted(models.items()):
        if G == 1:
            continue
        hard = model.hard_labels
        for j in range(K + 1):
            if j < K:
                ind = zero_mask[:, j].astype(int)
                b_key = BAND_KEYS[j]
                b_label = BAND_LABELS[j]
            else:
                ind = any_zero.astype(int)
                b_key = "any_zero"
                b_label = "At Least One Zero Category"

            chi2, pval, dof, cv = _cramers_v_and_chi2(hard, ind)
            comp_parts = []
            for comp_num in range(1, G + 1):
                c_mask = hard == comp_num
                if np.any(c_mask):
                    z_pct = 100.0 * float(np.mean(ind[c_mask]))
                    comp_parts.append(
                        f"Component {comp_num}: {z_pct:.2f}% ({int(np.sum(ind[c_mask]))}/{int(np.sum(c_mask))})"
                    )
                else:
                    comp_parts.append(f"Component {comp_num}: NA (0/0)")

            rows.append(
                {
                    "G": G,
                    "scope": f"mixture_G{G}",
                    "band_key": b_key,
                    "band_label": b_label,
                    "zero_schools": int(np.sum(ind)),
                    "total_schools": int(N),
                    "zero_prevalence_pct": float(100.0 * np.mean(ind)),
                    "chi2_stat": chi2,
                    "chi2_dof": dof,
                    "chi2_pvalue": pval,
                    "cramers_v": cv,
                    "component_zero_prevalence_breakdown": "; ".join(comp_parts),
                }
            )

    return pd.DataFrame(rows), summary_stats


def compare_against_baseline(
    models: Dict[int, FittedDMMModel],
    df_cohort: pd.DataFrame,
    baseline_csv: str,
    baseline_id_col: str,
    baseline_cluster_col: str,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Join DMM assignments to an external baseline assignment CSV (e.g., Hellinger
    K-Means K=2) strictly by school identifier and compute ARI and NMI.
    """
    b_path = Path(baseline_csv)
    if not b_path.exists():
        raise FileNotFoundError(f"Baseline assignment CSV not found at: {b_path}")

    df_base = pd.read_csv(b_path)
    for req_col in (baseline_id_col, baseline_cluster_col):
        if req_col not in df_base.columns:
            raise ValueError(
                f"Required column '{req_col}' not found in baseline CSV '{b_path}'. "
                f"Available columns: {list(df_base.columns)}"
            )

    if df_base[baseline_id_col].isna().any():
        raise ValueError(
            f"Baseline ID column '{baseline_id_col}' contains missing values."
        )
    if df_base[baseline_cluster_col].isna().any():
        raise ValueError(
            f"Baseline cluster column '{baseline_cluster_col}' contains missing values."
        )

    dup_base = int(df_base[baseline_id_col].duplicated().sum())
    if dup_base > 0:
        raise ValueError(
            f"Baseline CSV '{b_path}' contains {dup_base} duplicate school IDs in '{baseline_id_col}'. "
            "Deduplicate baseline assignments before comparing."
        )

    base_sub = pd.DataFrame(
        {
            "_school_id_resolved": df_base[baseline_id_col].astype(str),
            "_baseline_cluster": df_base[baseline_cluster_col].astype(str),
        }
    )

    dmm_ids = set(df_cohort["_school_id_resolved"].astype(str))
    base_ids = set(base_sub["_school_id_resolved"])
    unmatched_in_baseline = len(dmm_ids - base_ids)
    unmatched_in_dmm = len(base_ids - dmm_ids)

    merged = pd.merge(
        df_cohort[["_school_id_resolved"]].assign(_dmm_row=np.arange(len(df_cohort))),
        base_sub,
        on="_school_id_resolved",
        how="inner",
    )
    n_matched = len(merged)
    if n_matched == 0:
        raise ValueError(
            "Zero matching school IDs between DMM cohort and baseline CSV. "
            "Check --school-id-col and --baseline-id-col formatting."
        )

    dmm_idx = merged["_dmm_row"].to_numpy(dtype=int)
    base_labels = merged["_baseline_cluster"].to_numpy()
    n_base_clusters = int(pd.Series(base_labels).nunique())

    rows: List[Dict[str, Any]] = []
    g2_crosstab_str = ""

    for G, model in sorted(models.items()):
        dmm_labels = model.hard_labels[dmm_idx]
        ari = float(adjusted_rand_score(base_labels, dmm_labels))
        nmi = float(normalized_mutual_info_score(base_labels, dmm_labels))

        ct = pd.crosstab(
            pd.Series(dmm_labels, name=f"DMM_G{G}"),
            pd.Series(base_labels, name="Baseline"),
        )
        ct_compact = "; ".join(f"Comp{r}->{dict(ct.loc[r])}" for r in ct.index)
        if G == 2:
            g2_crosstab_str = ct.to_string()

        note = (
            "Same number of partitions (G=2 vs K=2); ARI/NMI measure partition agreement, not ground truth."
            if G == 2 and n_base_clusters == 2
            else f"Different partition counts (G={G} vs baseline K={n_base_clusters}); interpret agreement cautiously."
        )

        rows.append(
            {
                "G": G,
                "n_dmm_cohort": int(len(df_cohort)),
                "n_baseline_rows": int(len(df_base)),
                "n_matched_schools": int(n_matched),
                "unmatched_dmm_schools": int(unmatched_in_baseline),
                "unmatched_baseline_schools": int(unmatched_in_dmm),
                "baseline_unique_clusters": n_base_clusters,
                "ARI": ari,
                "NMI": nmi,
                "matched_avg_max_posterior": float(
                    np.mean(np.max(model.best_run.tau[dmm_idx], axis=1))
                ),
                "contingency_summary": ct_compact,
                "interpretation_note": note,
            }
        )

    meta_cmp = {
        "baseline_csv": str(b_path),
        "baseline_id_col": baseline_id_col,
        "baseline_cluster_col": baseline_cluster_col,
        "n_dmm_cohort": int(len(df_cohort)),
        "n_baseline_rows": int(len(df_base)),
        "n_matched_schools": int(n_matched),
        "unmatched_dmm_schools": int(unmatched_in_baseline),
        "unmatched_baseline_schools": int(unmatched_in_dmm),
        "baseline_unique_clusters": n_base_clusters,
        "g2_contingency_table": g2_crosstab_str,
    }
    return pd.DataFrame(rows), meta_cmp


# ---------------------------------------------------------------------------
# Matplotlib Visualizations (No Seaborn)
# ---------------------------------------------------------------------------


def generate_plots(
    models: Dict[int, FittedDMMModel],
    cv_df: pd.DataFrame,
    out_dir: Path,
    is_reconstructed: bool,
) -> List[str]:
    """Generate all five required diagnostic and comparison figures using matplotlib."""
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 9,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )

    g_sorted = sorted(models.keys())
    subtitle_tag = " [Reconstructed Counts - Exploratory]" if is_reconstructed else ""
    saved_files: List[str] = []

    # 1. bic_by_G.png
    bics = [models[g].bic for g in g_sorted]
    best_bic_g = g_sorted[int(np.argmin(bics))]
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.plot(
        g_sorted,
        bics,
        marker="o",
        linewidth=2,
        color="#1f4e78",
        label="BIC (lower is better)",
    )
    ax.scatter(
        [best_bic_g],
        [models[best_bic_g].bic],
        color="#c0392b",
        s=90,
        zorder=5,
        label=f"Lowest BIC (G={best_bic_g}: {models[best_bic_g].bic:,.1f})",
    )
    for g, val in zip(g_sorted, bics):
        ax.annotate(
            f"{val:,.1f}",
            (g, val),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=8.5,
        )
    ax.set_xticks(g_sorted)
    ax.set_xlabel("Number of Mixture Components (G)")
    ax.set_ylabel("Bayesian Information Criterion (BIC)")
    ax.set_title(f"Dirichlet-Multinomial Mixture BIC Across Candidate G{subtitle_tag}")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="best")
    fig.tight_layout()
    p_bic = out_dir / "bic_by_G.png"
    fig.savefig(p_bic, dpi=300)
    plt.close(fig)
    saved_files.append(p_bic.name)

    # 2. icl_by_G.png
    icls = [models[g].icl for g in g_sorted]
    best_icl_g = g_sorted[int(np.argmin(icls))]
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.plot(
        g_sorted,
        icls,
        marker="s",
        linewidth=2,
        color="#2e7d32",
        label="ICL = BIC + 2 * Entropy (lower is better)",
    )
    ax.scatter(
        [best_icl_g],
        [models[best_icl_g].icl],
        color="#c0392b",
        s=90,
        zorder=5,
        label=f"Lowest ICL (G={best_icl_g}: {models[best_icl_g].icl:,.1f})",
    )
    for g, val in zip(g_sorted, icls):
        ax.annotate(
            f"{val:,.1f}",
            (g, val),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=8.5,
        )
    ax.set_xticks(g_sorted)
    ax.set_xlabel("Number of Mixture Components (G)")
    ax.set_ylabel("Integrated Completed Likelihood Criterion (ICL)")
    ax.set_title(f"Dirichlet-Multinomial Mixture ICL Across Candidate G{subtitle_tag}")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="best")
    fig.tight_layout()
    p_icl = out_dir / "icl_by_G.png"
    fig.savefig(p_icl, dpi=300)
    plt.close(fig)
    saved_files.append(p_icl.name)

    # 3. heldout_loglik_by_G.png
    cv_summary = (
        cv_df.groupby("G")["heldout_mean_loglik_per_school"]
        .agg(["mean", "std"])
        .reindex(g_sorted)
    )
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.errorbar(
        g_sorted,
        cv_summary["mean"].to_numpy(),
        yerr=cv_summary["std"].fillna(0.0).to_numpy(),
        marker="o",
        linewidth=2,
        capsize=4,
        color="#6a1b9a",
        label="Mean Held-Out Log-Likelihood +/- 1 SD",
    )
    for g in g_sorted:
        fold_vals = cv_df.loc[
            cv_df["G"] == g, "heldout_mean_loglik_per_school"
        ].to_numpy()
        ax.scatter(
            np.full_like(fold_vals, g, dtype=float),
            fold_vals,
            color="#9c27b0",
            alpha=0.45,
            s=28,
            zorder=3,
            label="Individual CV Folds" if g == g_sorted[0] else None,
        )
    ax.set_xticks(g_sorted)
    ax.set_xlabel("Number of Mixture Components (G)")
    ax.set_ylabel("Held-Out Mean Log-Likelihood per School (nats)")
    ax.set_title(f"5-Fold Cross-Validated Predictive Log-Likelihood by G{subtitle_tag}")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="best")
    fig.tight_layout()
    p_cv = out_dir / "heldout_loglik_by_G.png"
    fig.savefig(p_cv, dpi=300)
    plt.close(fig)
    saved_files.append(p_cv.name)

    # 4. component_profiles_by_G.png
    multi_g = [g for g in g_sorted if g >= 2]
    if not multi_g:
        multi_g = g_sorted
    n_panels = len(multi_g)
    ncols = 2 if n_panels > 1 else 1
    nrows = math.ceil(n_panels / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(12.5, 4.3 * nrows), squeeze=False)
    band_colors = ["#8c2d04", "#d95f0e", "#fec44f", "#41ab5d", "#006837"]

    for idx, g in enumerate(multi_g):
        ax = axes[idx // ncols][idx % ncols]
        m = models[g]
        alpha = m.best_run.alpha
        means_pct = 100.0 * (alpha / np.sum(alpha, axis=1, keepdims=True))
        comp_labels = [
            f"Comp {c + 1}\n(pi={m.best_run.pi[c]:.2f}, n={m.hard_counts[c]})"
            for c in range(g)
        ]
        y_pos = np.arange(g)
        left = np.zeros(g, dtype=float)
        for j in range(5):
            vals = means_pct[:, j]
            ax.barh(
                y_pos,
                vals,
                left=left,
                color=band_colors[j],
                edgecolor="white",
                height=0.58,
                label=BAND_LABELS[j] if idx == 0 else None,
            )
            for c in range(g):
                if vals[c] >= 8.0:
                    ax.text(
                        left[c] + vals[c] / 2.0,
                        y_pos[c],
                        f"{vals[c]:.1f}%",
                        va="center",
                        ha="center",
                        fontsize=8,
                        color="black" if j in (2, 3) else "white",
                        fontweight="bold",
                    )
            left += vals
        ax.set_yticks(y_pos)
        ax.set_yticklabels(comp_labels)
        ax.set_xlim(0, 100)
        ax.set_xlabel("Model-Implied Mean Composition (%)")
        ax.set_title(
            f"G = {g} Model-Implied Component Compositions (alpha_g / sum(alpha_g))"
        )
        ax.grid(True, axis="x", linestyle="--", alpha=0.35)

    for empty_idx in range(n_panels, nrows * ncols):
        axes[empty_idx // ncols][empty_idx % ncols].axis("off")

    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=5,
        frameon=True,
    )
    fig.suptitle(
        f"Estimated Dirichlet-Multinomial Component Mean Profiles by G{subtitle_tag}",
        y=1.02,
        fontsize=12,
    )
    fig.tight_layout()
    p_prof = out_dir / "component_profiles_by_G.png"
    fig.savefig(p_prof, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved_files.append(p_prof.name)

    # 5. posterior_certainty_by_G.png
    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(12.0, 4.6))
    if multi_g:
        box_data = [np.max(models[g].best_run.tau, axis=1) for g in multi_g]
        bp = ax_left.boxplot(
            box_data,
            tick_labels=[f"G={g}" for g in multi_g],
            patch_artist=True,
            showmeans=True,
            meanprops={
                "marker": "D",
                "markerfacecolor": "#c0392b",
                "markeredgecolor": "#c0392b",
            },
        )
        for patch in bp["boxes"]:
            patch.set_facecolor("#a6bddb")
        ax_left.set_ylim(0.0, 1.03)
        ax_left.set_ylabel("Max Posterior Probability per School: max_g(tau_ig)")
        ax_left.set_xlabel("Candidate Mixture Model (G)")
        ax_left.set_title("Distribution of School Assignment Certainty")
        ax_left.grid(True, axis="y", linestyle="--", alpha=0.4)

        norm_ent = [models[g].normalized_entropy for g in multi_g]
        ambig_pct = [
            100.0 * float(np.mean(np.max(models[g].best_run.tau, axis=1) < 0.80))
            for g in multi_g
        ]
        x_idx = np.arange(len(multi_g))
        width = 0.36
        ax_right_twin = ax_right.twinx()
        b1 = ax_right.bar(
            x_idx - width / 2,
            norm_ent,
            width=width,
            color="#2b8cbe",
            label="Normalized Entropy (0 to 1)",
        )
        b2 = ax_right_twin.bar(
            x_idx + width / 2,
            ambig_pct,
            width=width,
            color="#e34a33",
            label="% Schools with max(tau_ig) < 0.80",
        )
        ax_right.set_xticks(x_idx)
        ax_right.set_xticklabels([f"G={g}" for g in multi_g])
        ax_right.set_ylim(0.0, 1.05)
        ax_right_twin.set_ylim(0.0, 105.0)
        ax_right.set_ylabel("Mean Normalized Assignment Entropy", color="#2b8cbe")
        ax_right_twin.set_ylabel("Ambiguous Assignments (% < 0.80)", color="#e34a33")
        ax_right.set_title("Assignment Entropy & Low-Certainty Share")
        ax_right.grid(True, axis="y", linestyle="--", alpha=0.4)

        lines = [b1, b2]
        lbls = [l.get_label() for l in lines]
        ax_right.legend(lines, lbls, loc="upper left")

    fig.suptitle(
        f"Posterior Membership Certainty Across Candidate Mixture Models{subtitle_tag}",
        fontsize=12,
    )
    fig.tight_layout()
    p_cert = out_dir / "posterior_certainty_by_G.png"
    fig.savefig(p_cert, dpi=300)
    plt.close(fig)
    saved_files.append(p_cert.name)

    return saved_files


# ---------------------------------------------------------------------------
# Decision Framework & Markdown Report Generation
# ---------------------------------------------------------------------------


def evaluate_decision_framework(
    models: Dict[int, FittedDMMModel],
    cv_df: pd.DataFrame,
) -> Tuple[str, str, Dict[str, Any]]:
    """
    Classify the empirical pattern into Outcome A, B, C, or D without forcing
    a positive clustering conclusion.
    """
    g_sorted = sorted(models.keys())
    best_bic_g = min(g_sorted, key=lambda g: models[g].bic)
    best_icl_g = min(g_sorted, key=lambda g: models[g].icl)

    cv_means = (
        cv_df.groupby("G")["heldout_mean_loglik_per_school"].mean().to_dict()
    )
    best_cv_g = max(g_sorted, key=lambda g: cv_means.get(g, float("-inf")))

    g2_model = models.get(2)
    g2_certainty_ok = (
        g2_model is not None
        and g2_model.avg_max_posterior >= 0.80
        and g2_model.mean_pairwise_ari >= 0.80
        and g2_model.n_valid_runs >= 1
    )

    if best_icl_g == 1 and (best_bic_g == 1 or best_cv_g == 1):
        code = "Outcome A"
        title = "Evidence Favors One Component (No Strong Support for Latent Mixture Groups)"
        explanation = (
            "The Integrated Completed Likelihood (ICL) prefers G=1, and either BIC or held-out "
            "predictive log-likelihood also favors G=1 (or shows weak/unstable separation for G >= 2). "
            "Under a finite Dirichlet-multinomial mixture specification, the school-level proficiency "
            "compositions do not provide strong statistical support for discrete latent mixture groups."
        )
    elif best_bic_g >= 2 and (
        best_icl_g == 1
        or models[best_bic_g].avg_max_posterior < 0.80
        or models[best_bic_g].mean_pairwise_ari < 0.75
    ):
        code = "Outcome B"
        title = "BIC Prefers Multiple Components, but ICL or Posterior Certainty Does Not"
        explanation = (
            f"BIC reaches its minimum at G={best_bic_g}, indicating that additional Dirichlet-multinomial "
            "components improve overall density approximation of the skewed/overdispersed composition "
            f"distribution. However, ICL favors G={best_icl_g} (or posterior assignment certainty / "
            "initialization stability is weak), showing substantial overlap between components rather than "
            "well-separated, discrete school groups."
        )
    elif best_icl_g == 2 and g2_certainty_ok:
        code = "Outcome C"
        title = "Two-Component Mixture (G=2) Supported by ICL, Certainty, and Stability"
        explanation = (
            "G=2 is favored by ICL (and supported by BIC, cross-validated log-likelihood, high posterior "
            f"assignment certainty [mean max posterior = {g2_model.avg_max_posterior:.3f}], and "
            f"initialization stability [pairwise ARI = {g2_model.mean_pairwise_ari:.3f}]). "
            "This strengthens the case for a model-based two-component descriptive summary of the "
            "observed compositions, but it does not prove that schools belong to two naturally discrete "
            "educational populations rather than a continuous proficiency gradient."
        )
    else:
        code = "Outcome D"
        title = f"More Than Two Components (ICL-Preferred G={best_icl_g}) Supported"
        explanation = (
            f"ICL favors G={best_icl_g} (BIC-preferred G={best_bic_g}; CV-preferred G={best_cv_g}). "
            "Inspect component profiles, effective sizes, posterior certainty, and initialization ARI "
            "carefully: higher component counts can capture multi-region skewness or tail curvature in "
            "compositional data without implying distinct official school types."
        )

    details = {
        "outcome_code": code,
        "outcome_title": title,
        "best_bic_G": int(best_bic_g),
        "best_icl_G": int(best_icl_g),
        "best_cv_G": int(best_cv_g),
        "g2_avg_max_posterior": float(g2_model.avg_max_posterior) if g2_model else None,
        "g2_mean_pairwise_ari": float(g2_model.mean_pairwise_ari) if g2_model else None,
    }
    return code, explanation, details


def generate_markdown_report(
    out_dir: Path,
    meta: Dict[str, Any],
    models: Dict[int, FittedDMMModel],
    sel_df: pd.DataFrame,
    cv_df: pd.DataFrame,
    prof_df: pd.DataFrame,
    zero_df: pd.DataFrame,
    zero_summary: Dict[str, Any],
    init_df: pd.DataFrame,
    baseline_df: Optional[pd.DataFrame],
    baseline_meta: Optional[Dict[str, Any]],
    outcome_code: str,
    outcome_explanation: str,
    outcome_details: Dict[str, Any],
) -> None:
    """Write a comprehensive, transparent markdown report summarizing all results."""
    lines: List[str] = []
    lines.append("# Dirichlet-Multinomial Mixture (DMM) Comparison Report")
    lines.append("")

    if meta.get("is_reconstructed_counts", False):
        lines.append("> **WARNING â€” RECONSTRUCTED-COUNT EXPLORATORY ANALYSIS:**")
        lines.append(
            "> Original integer proficiency count columns were not supplied; counts were reconstructed "
            "from percentages via deterministic largest-remainder allocation. Treat all likelihoods, "
            "criteria, and assignments as exploratory approximations rather than exact original observations."
        )
        lines.append("")

    lines.append("## 1. Scope and Study Context")
    lines.append(
        "- **Project:** Early Grade Literacy Profiling and Intervention Prioritization in the Philippines (Exploratory / Descriptive Analysis)."
    )
    lines.append(
        "- **Statistical Objective:** Evaluate whether a finite mixture of Dirichlet-multinomial distributions "
        "fitted to five-category school proficiency count vectors identifies defensible latent components "
        "compared against the existing Hellinger K-Means (K=2) partition."
    )
    lines.append(
        "- **Interpretive Guardrails:** Mixture components are descriptive statistical representations of "
        "observed school-level proficiency compositions. They do not establish causal mechanisms, rank schools, "
        "prescribe school-level interventions, or represent official DepEd classifications."
    )
    lines.append("")

    lines.append("## 2. Data Validation & Cohort Summary")
    lines.append(f"- **Dataset:** `{meta['dataset_path']}`")
    lines.append(f"- **Raw Rows:** {meta['total_rows_raw']:,}")
    lines.append(
        f"- **Denominator Column:** `{meta['denom_col']}` (minimum threshold `>= {meta['min_denom']}`)"
    )
    if meta.get("exclude_zero_schools", False):
        lines.append(
            f"- **Zero-Exclusion Filter (`--exclude-zero-schools`):** Enabled (excluded {meta['n_excluded_by_zero_filter']:,} schools with >= 1 zero count)"
        )
        lines.append(
            f"- **Denominator-Eligible Cohort (`n >= {meta['min_denom']}`):** {meta['n_denom_eligible_schools']:,} schools "
            f"(excluded by denominator threshold: {meta['n_excluded_by_denom']:,})"
        )
        lines.append(
            f"- **Final Zero-Free Analysis Cohort Retained:** {meta['n_eligible_schools']:,} schools "
            f"(total excluded from raw rows: {meta['n_excluded_schools']:,} = "
            f"{meta['n_excluded_by_denom']:,} denominator-excluded + {meta['n_excluded_by_zero_filter']:,} zero-excluded)"
        )
    else:
        lines.append(
            f"- **Eligible Cohort Retained:** {meta['n_eligible_schools']:,} schools (excluded: {meta['n_excluded_schools']:,})"
        )
    lines.append(f"- **School Identifier Used:** `{meta['school_id_col']}`")
    lines.append(
        f"- **Count Data Source Mode:** `{meta['count_source_mode']}` (`{meta['count_columns_used']}`)"
    )
    for note in meta.get("cohort_notes", []):
        lines.append(f"- **Cohort Note:** {note}")
    if "reconstruction_diagnostics" in meta:
        rd = meta["reconstruction_diagnostics"]
        lines.append(
            f"- **Reconstruction Error Summary:** MAE = {rd['reconstructed_pct_mae']:.4f} percentage points, "
            f"Max Abs Error = {rd['reconstructed_pct_max_abs_err']:.4f} percentage points."
        )
    lines.append("")

    lines.append("## 3. Model Selection & Posterior Certainty (G = 1..5)")
    lines.append(
        "- **BIC** (`-2 * logL + p * log(N)`) measures penalized density fit; lower BIC favors better marginal distribution approximation."
    )
    lines.append(
        "- **ICL** (`BIC + 2 * classification_entropy`) adds an entropy penalty for overlapping or uncertain component memberships; lower ICL favors well-separated clusters."
    )
    lines.append(
        "- A lower BIC alone does not establish discrete, well-separated school groups when ICL remains high or posterior certainty is low."
    )
    lines.append("")
    lines.append(sel_df.to_markdown(index=False))
    lines.append("")

    lines.append("## 4. Initialization Stability Across Restarts")
    lines.append(init_df.to_markdown(index=False))
    lines.append("")

    lines.append("## 5. Held-Out Predictive Evaluation (5-Fold Cross-Validation)")
    cv_agg = cv_df.groupby(["G", "stratification_mode"], as_index=False).agg(
        folds=("fold", "count"),
        cv_n_init=("cv_n_init", "first"),
        mean_heldout_loglik_per_school=("heldout_mean_loglik_per_school", "mean"),
        sd_heldout_loglik_per_school=("heldout_mean_loglik_per_school", "std"),
        mean_train_loglik_per_school=("train_mean_loglik_per_school", "mean"),
    )
    lines.append(cv_agg.to_markdown(index=False))
    lines.append("")
    lines.append(
        "*Note:* Held-out log-likelihood evaluates out-of-sample density prediction per school; higher values "
        "do not prove that mixture components correspond to discrete educational types."
    )
    lines.append("")

    if baseline_df is not None and baseline_meta is not None:
        lines.append("## 6. Comparison Against Existing Hellinger K-Means Baseline")
        lines.append(
            f"- **Baseline File:** `{baseline_meta['baseline_csv']}` (ID: `{baseline_meta['baseline_id_col']}`, "
            f"Cluster: `{baseline_meta['baseline_cluster_col']}`)"
        )
        lines.append(
            f"- **Cohort Overlap:** {baseline_meta['n_matched_schools']:,} matched schools "
            f"(DMM cohort: {baseline_meta['n_dmm_cohort']:,}; baseline rows: {baseline_meta['n_baseline_rows']:,}; "
            f"unmatched in baseline: {baseline_meta['unmatched_dmm_schools']:,}; "
            f"unmatched in DMM: {baseline_meta['unmatched_baseline_schools']:,})."
        )
        lines.append(
            "- **Interpretation Note:** ARI and NMI quantify partition agreement between methods, not proximity to ground truth."
        )
        lines.append("")
        lines.append(baseline_df.to_markdown(index=False))
        if baseline_meta.get("g2_contingency_table"):
            lines.append("")
            lines.append("**G=2 DMM vs. Baseline Contingency Table (Matched Cohort):**")
            lines.append("```text")
            lines.append(baseline_meta["g2_contingency_table"])
            lines.append("```")
        lines.append("")

    lines.append("## 7. Component Profiles (Model-Implied vs. Empirical Assigned Means)")
    lines.append(
        "- **Distinction:** `model_implied_mean_pct_*` equals `100 * alpha_gj / sum_k alpha_gk` (the Dirichlet prior mean of component g), "
        "whereas `empirical_school_mean_pct_*` is the sample mean of observed school proportions among schools hard-assigned to component g. "
        "Because schools are weighted by variable denominators `n_i` and soft posterior responsibilities `tau_ig`, these two quantities are distinct."
    )
    lines.append("")
    lines.append(prof_df.to_markdown(index=False))
    lines.append("")

    lines.append("## 8. Zero-Category Diagnostics")
    lines.append(
        f"- **Total Zero Cells:** {zero_summary['total_zero_cells']:,} / {zero_summary['total_cells']:,} "
        f"({zero_summary['total_zero_cell_pct']:.2f}%)"
    )
    lines.append(
        f"- **Schools with >= 1 Zero Band:** {zero_summary['schools_with_any_zero']:,} / {meta['n_eligible_schools']:,} "
        f"({zero_summary['schools_with_any_zero_pct']:.2f}%)"
    )
    lines.append("")
    lines.append(zero_df.to_markdown(index=False))
    lines.append("")
    lines.append(
        "*Statistical Note on Zeros:* Standard Dirichlet-multinomial components naturally generate sampling zeros "
        "without pseudocounts when a component's Dirichlet parameter `alpha_gj` is small relative to `n_i`. "
        "Therefore, statistical association (Cramer's V / chi-square) between component membership and band-zero indicators "
        "is expected when components differ in mean band shares and does not automatically invalidate the mixture. "
        "However, standard DMM does not include an explicit structural-zero point mass; if excess zeros beyond "
        "Dirichlet-multinomial sampling variation are suspected, a zero-inflated Dirichlet-multinomial (ZIDM) extension "
        "would be required."
    )
    lines.append("")

    lines.append("## 9. Decision Framework Synthesis")
    lines.append(
        f"### Selected Decision Classification: **{outcome_code} â€” {outcome_details['outcome_title']}**"
    )
    lines.append(f"- **BIC-Preferred G:** {outcome_details['best_bic_G']}")
    lines.append(f"- **ICL-Preferred G:** {outcome_details['best_icl_G']}")
    lines.append(f"- **5-Fold CV-Preferred G:** {outcome_details['best_cv_G']}")
    if outcome_details["g2_avg_max_posterior"] is not None:
        lines.append(
            f"- **G=2 Mean Max Posterior Probability:** {outcome_details['g2_avg_max_posterior']:.4f}"
        )
        lines.append(
            f"- **G=2 Mean Initialization Pairwise ARI:** {outcome_details['g2_mean_pairwise_ari']:.4f}"
        )
    lines.append("")
    lines.append(outcome_explanation)
    lines.append("")
    lines.append(
        "**Overall Conclusion:** Across every candidate specification, a finite mixture model provides an alternative "
        "statistical representation of the observed composition distribution, not proof of causal mechanisms or a "
        "policy-ready school classification."
    )
    lines.append("")

    all_warnings = [w for g in sorted(models.keys()) for w in models[g].warnings]
    if all_warnings:
        lines.append("## 10. Optimization & Convergence Warnings")
        for w in all_warnings:
            lines.append(f"- {w}")
        lines.append("")

    report_path = out_dir / "report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Synthetic Self-Test (--self-test)
# ---------------------------------------------------------------------------


def run_synthetic_self_test(seed: int = 42, n_jobs: int = -1) -> None:
    """
    Verify core mathematical, numerical, and algorithmic invariants on a
    synthetic 2-component Dirichlet-multinomial dataset containing exact zeros.
    """
    print("=" * 72, flush=True)
    print("RUNNING SYNTHETIC DIRICHLET-MULTINOMIAL MIXTURE SELF-TEST", flush=True)
    print("=" * 72, flush=True)
    rng = np.random.default_rng(seed)

    N_syn = 300
    pi_true = np.array([0.45, 0.55])
    alpha_true = np.array(
        [
            [6.0, 5.0, 2.5, 0.8, 0.3],
            [0.4, 0.8, 2.5, 5.5, 6.5],
        ],
        dtype=np.float64,
    )
    z_true = rng.choice([0, 1], size=N_syn, p=pi_true)
    n_syn = rng.integers(12, 85, size=N_syn, endpoint=True)
    X_syn = np.zeros((N_syn, 5), dtype=np.int64)
    for i in range(N_syn):
        p_draw = rng.dirichlet(alpha_true[z_true[i]])
        X_syn[i] = rng.multinomial(int(n_syn[i]), p_draw)

    zero_cells = int(np.sum(X_syn == 0))
    assert zero_cells > 0, "Expected synthetic counts to contain exact zeros."
    print(
        f"[CHECK 1] Synthetic dataset generated: N={N_syn}, exact zero cells={zero_cells}.",
        flush=True,
    )

    zero_row_idx = int(np.where(np.any(X_syn == 0, axis=1))[0][0])
    logp_vec = dm_logpmf_component(X_syn, n_syn, alpha_true[0])
    assert np.all(np.isfinite(logp_vec)), "dm_logpmf_component produced non-finite values!"

    xi = X_syn[zero_row_idx]
    ni = float(n_syn[zero_row_idx])
    a0 = alpha_true[0]
    A0 = float(np.sum(a0))
    manual_lp = (
        math.lgamma(ni + 1.0)
        - sum(math.lgamma(float(xij) + 1.0) for xij in xi)
        + math.lgamma(A0)
        - math.lgamma(A0 + ni)
        + sum(
            math.lgamma(float(a0[j]) + float(xi[j])) - math.lgamma(float(a0[j]))
            for j in range(5)
        )
    )
    assert abs(float(logp_vec[zero_row_idx]) - manual_lp) < 1e-10, (
        f"Log-PMF mismatch on zero-containing row: {logp_vec[zero_row_idx]} vs {manual_lp}"
    )
    print(
        "[CHECK 2] PASS: Log-PMF is finite with exact zeros and matches analytical formula (< 1e-10).",
        flush=True,
    )

    m1 = fit_dmm_for_G(
        X=X_syn, n=n_syn, G=1, n_init=5, seed=seed, max_iter=300, tol=1e-6, n_jobs=n_jobs
    )
    assert m1.best_run.converged, "G=1 failed to converge."
    assert m1.n_params == 5, f"Expected 5 free parameters for G=1, got {m1.n_params}."
    assert abs(m1.bic - m1.icl) < 1e-9, "For G=1, ICL must equal BIC."
    assert np.allclose(
        np.sum(m1.best_run.tau, axis=1), 1.0, atol=1e-12
    ), "G=1 posteriors do not sum to 1."
    assert (
        m1.best_run.max_ll_drop <= 1e-6
    ), f"G=1 EM log-likelihood decreased by {m1.best_run.max_ll_drop}."
    print(
        f"[CHECK 3] PASS: G=1 converged in {m1.best_run.n_iter} iterations "
        f"(logL={m1.best_run.log_likelihood:.2f}, BIC=ICL={m1.bic:.2f}).",
        flush=True,
    )

    m2 = fit_dmm_for_G(
        X=X_syn, n=n_syn, G=2, n_init=10, seed=seed, max_iter=300, tol=1e-6, n_jobs=n_jobs
    )
    assert m2.best_run.converged, "G=2 failed to converge."
    assert m2.n_params == 11, f"Expected 11 free parameters for G=2, got {m2.n_params}."
    row_sums = np.sum(m2.best_run.tau, axis=1)
    assert np.all(np.isfinite(m2.best_run.tau)), "G=2 posterior matrix has non-finite values."
    assert np.all(
        (m2.best_run.tau >= 0.0) & (m2.best_run.tau <= 1.0)
    ), "G=2 posteriors outside [0, 1]."
    assert (
        np.max(np.abs(row_sums - 1.0)) < 1e-12
    ), f"G=2 posteriors max row-sum error = {np.max(np.abs(row_sums - 1.0))}"
    assert (
        m2.best_run.max_ll_drop <= 1e-6
    ), f"G=2 EM log-likelihood decreased by {m2.best_run.max_ll_drop}."
    assert (
        m2.best_run.log_likelihood > m1.best_run.log_likelihood
    ), "G=2 should improve logL over G=1 on 2-component data."
    recovery_ari = float(adjusted_rand_score(z_true, m2.hard_labels))
    assert (
        recovery_ari > 0.85
    ), f"Expected high synthetic recovery ARI (> 0.85), got {recovery_ari:.4f}."
    print(
        f"[CHECK 4] PASS: G=2 converged in {m2.best_run.n_iter} iterations "
        f"(logL={m2.best_run.log_likelihood:.2f}, BIC={m2.bic:.2f}, ICL={m2.icl:.2f}, "
        f"recovery ARI={recovery_ari:.4f}, max_ll_drop={m2.best_run.max_ll_drop:.2e}).",
        flush=True,
    )
    print("=" * 72, flush=True)
    print("ALL SYNTHETIC SELF-TESTS PASSED.", flush=True)
    print("=" * 72, flush=True)


# ---------------------------------------------------------------------------
# Main Experiment Orchestration
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Dirichlet-Multinomial Mixture (DMM) Comparison for CRLA School-Proficiency Data."
    )
    parser.add_argument(
        "--data-csv",
        type=str,
        default="data/CRLA_2025_2026.csv",
        help="Path to the CRLA dataset CSV (default: data/CRLA_2025_2026.csv).",
    )
    parser.add_argument(
        "--output-base-dir",
        type=str,
        default="outputs/crla_clustering_results/dirichlet_multinomial_mixture",
        help="Base output directory; a timestamped subfolder will be created inside.",
    )
    parser.add_argument(
        "--run-tag",
        type=str,
        default=None,
        help="Optional suffix appended to the timestamped output folder name.",
    )
    parser.add_argument(
        "--count-cols",
        nargs=5,
        default=None,
        metavar=("LOW_EMERG", "HIGH_EMERG", "DEVELOPING", "TRANSITIONING", "AT_GRADE"),
        help="Explicit names of the 5 original integer proficiency-band count columns.",
    )
    parser.add_argument(
        "--allow-reconstructed-counts",
        action="store_true",
        help="Allow experimental fallback reconstructing counts from percentages via largest-remainder allocation.",
    )
    parser.add_argument(
        "--denom-col",
        type=str,
        default="n_test_takers",
        help="Denominator column name (default: n_test_takers).",
    )
    parser.add_argument(
        "--min-denom",
        type=int,
        default=12,
        help="Minimum school denominator threshold (default: 12).",
    )
    parser.add_argument(
        "--exclude-zero-schools",
        action="store_true",
        help="Exclude schools where at least one of the five proficiency-band counts is zero.",
    )
    parser.add_argument(
        "--sum-tol",
        type=int,
        default=0,
        help="Allowed integer tolerance between sum of 5 count columns and denom-col (default: 0).",
    )
    parser.add_argument(
        "--school-id-col",
        type=str,
        default=None,
        help="School identifier column name in the main dataset.",
    )
    parser.add_argument(
        "--region-col",
        type=str,
        default=None,
        help="Optional region column name for stratified 5-fold cross-validation.",
    )
    parser.add_argument(
        "--baseline-csv",
        type=str,
        default=None,
        help="Optional path to existing Hellinger K=2 assignment CSV for ARI/NMI comparison.",
    )
    parser.add_argument(
        "--baseline-id-col",
        type=str,
        default=None,
        help="School identifier column name in --baseline-csv.",
    )
    parser.add_argument(
        "--baseline-cluster-col",
        type=str,
        default=None,
        help="Cluster label column name in --baseline-csv.",
    )
    parser.add_argument(
        "--g-values",
        nargs="+",
        type=int,
        default=[1, 2, 3, 4, 5],
        help="Candidate mixture component counts G to fit (default: 1 2 3 4 5).",
    )
    parser.add_argument(
        "--n-init",
        type=int,
        default=30,
        help="Number of EM random initializations for full-cohort fits (default: 30).",
    )
    parser.add_argument(
        "--cv-folds",
        type=int,
        default=5,
        help="Number of cross-validation folds (default: 5).",
    )
    parser.add_argument(
        "--cv-n-init",
        type=int,
        default=10,
        help="Number of EM initializations per training fold during CV (default: 10).",
    )
    parser.add_argument(
        "--max-iter",
        type=int,
        default=350,
        help="Maximum EM iterations per initialization (default: 350).",
    )
    parser.add_argument(
        "--tol",
        type=float,
        default=1e-6,
        help="EM log-likelihood convergence tolerance (default: 1e-6).",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=-1,
        help="Number of worker processes for parallel EM starts (-1 uses up to 8 CPU cores).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Fixed random seed for deterministic execution (default: 42).",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run built-in synthetic-data verification suite and exit.",
    )
    return parser.parse_args(argv)


def create_timestamped_run_dir(base_dir: str, run_tag: Optional[str]) -> Path:
    base = Path(base_dir)
    base.mkdir(parents=True, exist_ok=True)
    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    folder_name = f"run_{ts}" if not run_tag else f"run_{ts}_{run_tag}"
    out_dir = base / folder_name
    suffix = 1
    while out_dir.exists():
        out_dir = base / f"{folder_name}_{suffix}"
        suffix += 1
    out_dir.mkdir(parents=True, exist_ok=False)
    return out_dir


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)

    if args.self_test:
        run_synthetic_self_test(seed=args.seed, n_jobs=args.n_jobs)
        return 0

    if args.baseline_csv is not None and (
        args.baseline_id_col is None or args.baseline_cluster_col is None
    ):
        raise ValueError(
            "When --baseline-csv is provided, both --baseline-id-col and --baseline-cluster-col must be specified."
        )

    g_values = sorted(set(args.g_values))
    if any(g < 1 for g in g_values):
        raise ValueError(f"All G values must be >= 1; got {g_values}.")

    t_start = time.time()
    print(
        "[STEP 1/6] Loading and validating CRLA proficiency count data...",
        flush=True,
    )
    df_cohort, X, n, id_source, meta = load_and_validate_cohort(args)
    out_dir = create_timestamped_run_dir(args.output_base_dir, args.run_tag)
    workers_used = _resolve_n_workers(args.n_jobs, args.n_init)
    print(f"[INFO] Eligible cohort size: {len(df_cohort):,} schools.", flush=True)
    print(f"[INFO] Parallel worker processes: {workers_used}", flush=True)
    print(f"[INFO] Output directory: {out_dir}", flush=True)

    print(
        f"[STEP 2/6] Fitting Dirichlet-multinomial mixtures for G={g_values} ({args.n_init} initializations each)...",
        flush=True,
    )
    models: Dict[int, FittedDMMModel] = {}
    for G in g_values:
        t_g = time.time()
        m = fit_dmm_for_G(
            X=X,
            n=n,
            G=G,
            n_init=args.n_init,
            seed=args.seed,
            max_iter=args.max_iter,
            tol=args.tol,
            n_jobs=args.n_jobs,
        )
        models[G] = m
        print(
            f"  -> G={G} ({time.time() - t_g:.1f}s): logL={m.best_run.log_likelihood:,.2f}, p={m.n_params}, "
            f"BIC={m.bic:,.2f}, ICL={m.icl:,.2f}, "
            f"mean_max_post={m.avg_max_posterior:.4f}, "
            f"init_ARI={m.mean_pairwise_ari:.4f}, status={m.best_run.status}",
            flush=True,
        )

    sel_rows: List[Dict[str, Any]] = []
    init_rows: List[Dict[str, Any]] = []
    for G in g_values:
        m = models[G]
        eff_str = "; ".join(
            f"Comp{g + 1}:{m.effective_sizes[g]:.1f}" for g in range(G)
        )
        hard_str = "; ".join(f"Comp{g + 1}:{m.hard_counts[g]}" for g in range(G))
        weights_str = "; ".join(
            f"Comp{g + 1}:{m.best_run.pi[g]:.4f}" for g in range(G)
        )
        sel_rows.append(
            {
                "G": G,
                "n_schools": m.n_schools,
                "n_free_params": m.n_params,
                "log_likelihood": m.best_run.log_likelihood,
                "BIC": m.bic,
                "ICL": m.icl,
                "classification_entropy": m.classification_entropy,
                "avg_assignment_entropy": m.mean_entropy,
                "normalized_assignment_entropy": m.normalized_entropy,
                "avg_max_posterior_prob": m.avg_max_posterior,
                "min_school_max_posterior_prob": m.min_max_posterior,
                "max_school_max_posterior_prob": m.max_max_posterior,
                "overall_min_posterior_prob": m.overall_min_posterior,
                "overall_max_posterior_prob": m.overall_max_posterior,
                "mixture_weights": weights_str,
                "effective_component_sizes": eff_str,
                "hard_assigned_counts": hard_str,
                "best_run_status": m.best_run.status,
                "best_run_iterations": m.best_run.n_iter,
                "n_converged_runs": m.n_converged_runs,
                "n_valid_runs": m.n_valid_runs,
                "n_degenerate_runs": m.n_degenerate_runs,
                "warnings": " | ".join(m.warnings) if m.warnings else "none",
            }
        )

        finite_lls = [
            r.log_likelihood for r in m.all_runs if np.isfinite(r.log_likelihood)
        ]
        init_rows.append(
            {
                "G": G,
                "total_initializations": m.n_total_runs,
                "converged_runs": m.n_converged_runs,
                "convergence_rate": float(m.n_converged_runs / m.n_total_runs),
                "valid_nondegenerate_runs": m.n_valid_runs,
                "degenerate_runs": m.n_degenerate_runs,
                "boundary_hit_runs": m.n_boundary_runs,
                "best_log_likelihood": m.best_run.log_likelihood,
                "median_log_likelihood": float(np.median(finite_lls)),
                "min_log_likelihood": float(np.min(finite_lls)),
                "runs_within_1_loglik_of_best": m.runs_within_1_ll,
                "pairwise_ari_mean": m.mean_pairwise_ari,
                "pairwise_ari_sd": m.sd_pairwise_ari,
                "pairwise_ari_min": m.min_pairwise_ari,
                "pairwise_ari_max": m.max_pairwise_ari,
            }
        )

    sel_df = pd.DataFrame(sel_rows)
    init_df = pd.DataFrame(init_rows)
    sel_df.to_csv(out_dir / "model_selection.csv", index=False, encoding="utf-8")
    init_df.to_csv(out_dir / "initialization_stability.csv", index=False, encoding="utf-8")

    for G in g_values:
        m = models[G]
        tau = m.best_run.tau
        safe_log_tau = np.where(tau > 0.0, np.log(np.maximum(tau, 1e-300)), 0.0)
        school_ent = -np.sum(tau * safe_log_tau, axis=1)
        assign_df = pd.DataFrame(
            {
                "school_id": df_cohort["_school_id_resolved"].to_numpy(),
                "n_test_takers": n,
                "assigned_component": m.hard_labels,
                "assigned_component_label": [f"Component {c}" for c in m.hard_labels],
                "max_posterior_prob": np.max(tau, axis=1),
                "assignment_entropy": school_ent,
            }
        )
        for g_idx in range(G):
            assign_df[f"posterior_component_{g_idx + 1}"] = tau[:, g_idx]
        assign_df.to_csv(
            out_dir / f"school_assignments_G{G}.csv", index=False, encoding="utf-8"
        )

    print(
        f"[STEP 3/6] Running {args.cv_folds}-fold cross-validation "
        f"({args.cv_n_init} initializations per training fold)...",
        flush=True,
    )
    cv_df, strat_mode = run_cross_validation(
        X=X,
        n=n,
        df_cohort=df_cohort,
        g_values=g_values,
        n_folds=args.cv_folds,
        cv_n_init=args.cv_n_init,
        seed=args.seed,
        region_col=args.region_col,
        max_iter=args.max_iter,
        tol=args.tol,
        n_jobs=args.n_jobs,
    )
    cv_df.to_csv(out_dir / "cross_validation.csv", index=False, encoding="utf-8")
    meta["cv_stratification_mode"] = strat_mode

    print(
        "[STEP 4/6] Computing component profiles and zero-category diagnostics...",
        flush=True,
    )
    prof_df = build_component_profiles(models=models, X=X, n=n)
    prof_df.to_csv(out_dir / "component_profiles.csv", index=False, encoding="utf-8")

    zero_df, zero_summary = build_zero_diagnostics(models=models, X=X)
    zero_df.to_csv(out_dir / "zero_diagnostics.csv", index=False, encoding="utf-8")

    baseline_df: Optional[pd.DataFrame] = None
    baseline_meta: Optional[Dict[str, Any]] = None
    if args.baseline_csv is not None:
        print(
            "[STEP 5/6] Comparing DMM assignments against baseline Hellinger partition...",
            flush=True,
        )
        baseline_df, baseline_meta = compare_against_baseline(
            models=models,
            df_cohort=df_cohort,
            baseline_csv=args.baseline_csv,
            baseline_id_col=args.baseline_id_col,
            baseline_cluster_col=args.baseline_cluster_col,
        )
        baseline_df.to_csv(
            out_dir / "baseline_comparison.csv", index=False, encoding="utf-8"
        )
        g2_row = baseline_df.loc[baseline_df["G"] == 2]
        if not g2_row.empty:
            print(
                f"  -> G=2 vs. Baseline (matched N={int(g2_row['n_matched_schools'].iloc[0])}): "
                f"ARI={float(g2_row['ARI'].iloc[0]):.4f}, NMI={float(g2_row['NMI'].iloc[0]):.4f}",
                flush=True,
            )
    else:
        print(
            "[STEP 5/6] No --baseline-csv supplied; skipping baseline comparison.",
            flush=True,
        )

    print(
        "[STEP 6/6] Generating plots, decision summary, and run artifacts...",
        flush=True,
    )
    plot_files = generate_plots(
        models=models,
        cv_df=cv_df,
        out_dir=out_dir,
        is_reconstructed=bool(meta.get("is_reconstructed_counts", False)),
    )

    outcome_code, outcome_explanation, outcome_details = evaluate_decision_framework(
        models=models, cv_df=cv_df
    )

    generate_markdown_report(
        out_dir=out_dir,
        meta=meta,
        models=models,
        sel_df=sel_df,
        cv_df=cv_df,
        prof_df=prof_df,
        zero_df=zero_df,
        zero_summary=zero_summary,
        init_df=init_df,
        baseline_df=baseline_df,
        baseline_meta=baseline_meta,
        outcome_code=outcome_code,
        outcome_explanation=outcome_explanation,
        outcome_details=outcome_details,
    )

    elapsed_sec = round(time.time() - t_start, 2)
    run_summary = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "elapsed_seconds": elapsed_sec,
        "output_directory": str(out_dir),
        "configuration": {
            "seed": args.seed,
            "g_values": g_values,
            "n_init_full": args.n_init,
            "cv_folds": args.cv_folds,
            "cv_n_init": args.cv_n_init,
            "max_iter": args.max_iter,
            "tol": args.tol,
            "n_jobs": workers_used,
            "min_denom": args.min_denom,
            "exclude_zero_schools": bool(args.exclude_zero_schools),
            "sum_tol": args.sum_tol,
            "allow_reconstructed_counts": bool(args.allow_reconstructed_counts),
        },
        "data_metadata": meta,
        "zero_summary": zero_summary,
        "decision_framework": outcome_details,
        "baseline_comparison_metadata": baseline_meta,
        "generated_plots": plot_files,
    }
    (out_dir / "run_summary.json").write_text(
        json.dumps(run_summary, indent=2), encoding="utf-8"
    )

    print("=" * 72, flush=True)
    print(
        f"COMPLETED IN {elapsed_sec:.2f}s | Classification: {outcome_code}",
        flush=True,
    )
    print(f"All outputs saved to: {out_dir}", flush=True)
    print("=" * 72, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())