"""This file tests different implementations of Longstaff-Schwartz for American put options to find the fastest approach."""

import numba
import torch
from numba import njit, prange
import time

import numpy as np


def longstaff_schwartz(S_0, K, tau, r, sigma, n_paths=10_000, n_steps=100):
    increments = np.random.normal(0, 1, (n_paths, n_steps))

    dt = tau / n_steps

    increments = np.exp((r-sigma**2/2)*dt +
                        sigma*np.sqrt(dt)*increments)

    paths = np.empty((n_paths, n_steps + 1))
    paths[:, 0] = S_0
    paths[:, 1:] = increments
    paths = np.cumprod(paths, axis=1)

    cashflow = np.maximum(0, K - paths[:, -1])

    df = np.exp(-r * dt)

    for t in range(n_steps - 1, 0, -1):
        cashflow = cashflow * df
        S_t = paths[:, t]

        itm_mask = S_t < K

        if not np.any(itm_mask):
            continue

        X_itm = S_t[itm_mask]
        Y_itm = cashflow[itm_mask]

        coeffs = np.polyfit(X_itm, Y_itm, deg=2)

        continuation_value = np.polyval(coeffs, X_itm)

        exercise_value = K - X_itm

        exercise_mask = exercise_value > continuation_value

        actual_itm_indices = np.where(itm_mask)[0]
        exercises_indices = actual_itm_indices[exercise_mask]

        cashflow[exercises_indices] = exercise_value[exercise_mask]

    option_price = np.mean(cashflow * df)

    return option_price


@njit(parallel=True, fastmath=True)
def longstaff_schwartz_max_parallel(S_0, K, tau, r, sigma, seed, n_paths=100_000, n_steps=100):
    dt = np.float32(tau / n_steps)
    df = np.float32(np.exp(-r * dt))
    S_0_f = np.float32(S_0)
    K_f = np.float32(K)
    drift = np.float32((r - 0.5 * sigma**2) * dt)
    volsdt = np.float32(sigma * np.sqrt(dt))

    paths = np.empty((n_paths, n_steps + 1), dtype=np.float32)

    # --- 1. Path generation: per-thread RNG, no shared normals array ---
    for i in prange(n_paths):
        # Seed once per path using path index — gives reproducibility AND thread safety.
        # (Numba's RNG is per-thread under the hood; seeding inside prange is safe.)
        np.random.seed(seed * 1000003 + i * 2654435761)

        paths[i, 0] = S_0_f
        price = S_0_f
        for j in range(n_steps):
            z = np.float32(np.random.normal(0.0, 1.0))
            price *= np.float32(np.exp(drift + volsdt * z))
            paths[i, j + 1] = price

    # --- 2. Terminal cashflow ---
    cashflow = np.empty(n_paths, dtype=np.float32)
    for i in prange(n_paths):
        payoff = K_f - paths[i, n_steps]
        cashflow[i] = payoff if payoff > np.float32(0.0) else np.float32(0.0)

    # --- 3. Backward induction (unchanged logic, but accumulate sums in float64) ---
    for t in range(n_steps - 1, 0, -1):
        cashflow *= df

        # Sums in float64 even though data is float32 — prevents catastrophic
        # cancellation when summing 100k terms. Critical for the normal equations.
        s1, sx, sx2, sx3, sx4 = 0.0, 0.0, 0.0, 0.0, 0.0
        sy, sxy, sx2y = 0.0, 0.0, 0.0

        for i in prange(n_paths):
            S_it = paths[i, t]
            if S_it < K_f:
                x = float(S_it)
                y = float(cashflow[i])
                x2 = x * x
                s1 += 1.0
                sx += x
                sx2 += x2
                sx3 += x2 * x
                sx4 += x2 * x2
                sy += y
                sxy += x * y
                sx2y += x2 * y

        if s1 < 3.0:
            continue

        det = (s1*(sx2*sx4 - sx3*sx3) - sx *
               (sx*sx4 - sx3*sx2) + sx2*(sx*sx3 - sx2*sx2))
        if abs(det) < 1e-12:
            continue
        inv = 1.0 / det

        b0 = ((sx2*sx4 - sx3*sx3)*sy + (sx2*sx3 - sx*sx4)
              * sxy + (sx*sx3 - sx2*sx2)*sx2y) * inv
        b1 = ((sx3*sx2 - sx*sx4)*sy + (s1*sx4 - sx2*sx2)
              * sxy + (sx*sx2 - s1*sx3)*sx2y) * inv
        b2 = ((sx*sx3 - sx2*sx2)*sy + (sx*sx2 - s1*sx3)
              * sxy + (s1*sx2 - sx*sx)*sx2y) * inv

        # Cast back to f32 for the parallel decision loop
        b0_f, b1_f, b2_f = np.float32(b0), np.float32(b1), np.float32(b2)

        for i in prange(n_paths):
            S_it = paths[i, t]
            if S_it < K_f:
                cont = b0_f + b1_f * S_it + b2_f * S_it * S_it
                exer = K_f - S_it
                if exer > cont:
                    cashflow[i] = exer

    total = 0.0
    for i in prange(n_paths):
        total += float(cashflow[i])
    return (total / n_paths) * float(df)


def longstaff_schwartz_torch(S_0, K, tau, r, sigma, n_paths=100_000, n_steps=1000, device="cuda"):
    # Target execution engine (e.g., "cuda", "mps", or "cpu")
    dev = torch.device(device)

    dt = tau / n_steps
    df = torch.exp(torch.tensor(-r * dt, device=dev))

    # --- 1. Fast GPU Path Generation ---
    rands = torch.randn((n_paths, n_steps), device=dev)
    log_increments = (r - 0.5 * sigma**2) * dt + sigma * \
        torch.sqrt(torch.tensor(dt, device=dev)) * rands

    paths = torch.empty((n_paths, n_steps + 1), device=dev)
    paths[:, 0] = torch.log(torch.tensor(S_0, device=dev))
    torch.cumsum(log_increments, dim=1, out=paths[:, 1:])
    paths[:, 1:] += paths[:, 0:1]
    torch.exp_(paths)  # In-place exponential allocation

    # --- 2. Initialize Terminal State ---
    cashflow = torch.maximum(torch.tensor(0.0, device=dev), K - paths[:, -1])

    # --- 3. Backward Loop ---
    for t in range(n_steps - 1, 0, -1):
        cashflow *= df
        S_t = paths[:, t]

        # --- No sync: use float mask instead of boolean branch ---
        w = (S_t < K).float()
        x = S_t * w
        x2 = x * S_t          # x^2, zero for OTM paths

        y = cashflow * w
        s1 = w.sum()
        sx = x.sum()
        sx2 = x2.sum()
        sx3 = (x2 * S_t).sum()
        sx4 = (x2 * x).sum()
        sy = y.sum()
        sxy = (x * y).sum()
        sx2y = (x2 * y).sum()

        # scalar compare, no GPU->CPU sync needed (it's a 0-dim tensor)
        if s1 < 3.0:
            continue

        # --- Cramer's rule: solve 3x3 normal equations entirely on GPU ---
        det = (s1 * (sx2 * sx4 - sx3 * sx3)
               - sx * (sx * sx4 - sx3 * sx2)
               + sx2 * (sx * sx3 - sx2 * sx2))

        if det.abs() < 1e-12:
            continue

        inv = 1.0 / det
        b0 = ((sx2*sx4 - sx3*sx3)*sy + (sx2*sx3 - sx * sx4)
              * sxy + (sx * sx3 - sx2*sx2)*sx2y) * inv
        b1 = ((sx3*sx2 - sx * sx4)*sy + (s1 * sx4 - sx2*sx2)
              * sxy + (sx * sx2 - s1 * sx3)*sx2y) * inv
        b2 = ((sx * sx3 - sx2*sx2)*sy + (sx * sx2 - s1 * sx3)
              * sxy + (s1 * sx2 - sx * sx)*sx2y) * inv

        # --- Evaluate on ALL paths; w gates the exercise decision ---
        continuation = b0 + b1 * S_t + b2 * S_t * S_t
        exercise = K - S_t
        do_exercise = (exercise > continuation) & (
            w > 0)   # no sync, stays on GPU

        cashflow = torch.where(do_exercise, exercise, cashflow)

    return (torch.mean(cashflow) * df).item()


# @jit(static_argnames=("n_paths", "n_steps"))
# def longstaff_schwartz_jax(S_0, K, tau, r, sigma, n_paths=100_000, n_steps=1000, key=None):
#     if key is None:
#         key = jax.random.PRNGKey(42)

#     dt = tau / n_steps
#     df = jnp.exp(-r * dt)

#     # 1. Paths Generation
#     rands = jax.random.normal(key, (n_paths, n_steps))
#     log_increments = (r - 0.5 * sigma**2) * dt + sigma * jnp.sqrt(dt) * rands

#     # Reconstruct paths via cumsum
#     paths_log = jnp.hstack(
#         [jnp.full((n_paths, 1), jnp.log(S_0)), log_increments])
#     paths = jnp.exp(jnp.cumsum(paths_log, axis=1))

#     cashflow = jnp.maximum(0.0, K - paths[:, -1])

#     # To use jax.lax.fori_loop or static compilation, we step backwards using standard python
#     # but let JAX trace the execution tree graph.
#     for t in range(n_steps - 1, 0, -1):
#         cashflow = cashflow * df
#         S_t = paths[:, t]

#         # Multi-mask mapping via conditional multipliers (keeps matrix sizes static)
#         itm_mask = (S_t < K).astype(jnp.float32)

#         # Weighted Design Matrix Formulation
#         # Paths that are OTM get forced to 0 so they don't corrupt the regression coefficients
#         A = jnp.column_stack((itm_mask, S_t * itm_mask, S_t**2 * itm_mask))
#         Y = cashflow * itm_mask

#         # Solve Normal Equations directly: (A^T A)^-1 * A^T * Y
#         # Adding a tiny ridge penalty (1e-6) prevents matrix singular errors if zero paths are ITM
#         ATA = A.T @ A + jnp.eye(3) * 1e-6
#         ATY = A.T @ Y
#         coeffs = jnp.linalg.solve(ATA, ATY)

#         # Evaluate
#         continuation_value = coeffs[0] + coeffs[1] * S_t + coeffs[2] * S_t**2
#         exercise_value = K - S_t

#         # Decide early exercise criteria
#         exercise_condition = (
#             exercise_value > continuation_value) * (itm_mask > 0)

#         # Blend values using selection matrices
#         cashflow = jnp.where(exercise_condition, exercise_value, cashflow)

#     return jnp.mean(cashflow) * df


# @jit(static_argnames=("n_paths", "n_steps"))
# def longstaff_schwartz_jax_optimized(S_0, K, tau, r, sigma, n_paths=100_000, n_steps=1000, key=None):
#     if key is None:
#         key = jax.random.PRNGKey(42)

#     dt = tau / n_steps
#     df = jnp.exp(-r * dt)

#     # 1. Paths Generation (Same as before)
#     rands = jax.random.normal(key, (n_paths, n_steps))
#     log_increments = (r - 0.5 * sigma**2) * dt + sigma * jnp.sqrt(dt) * rands
#     paths_log = jnp.hstack(
#         [jnp.full((n_paths, 1), jnp.log(S_0)), log_increments])
#     paths = jnp.exp(jnp.cumsum(paths_log, axis=1))

#     # Initialize terminal cash flows
#     initial_cashflow = jnp.maximum(0.0, K - paths[:, -1])

#     # 2. Define the single-step backward scan function for lax.fori_loop
#     # loop_idx goes from 0 to (n_steps - 2)
#     def backward_step(loop_idx, current_cashflow):
#         t = (n_steps - 1) - loop_idx
#         cashflow_discounted = current_cashflow * df
#         S_t = paths[:, t]

#         w = (S_t < K).astype(jnp.float32)
#         x = S_t * w
#         x2 = x * S_t          # S_t^2 * w, same as Torch fix

#         y = cashflow_discounted * w
#         s1 = w.sum()
#         sx = x.sum()
#         sx2 = x2.sum()
#         sx3 = (x2 * S_t).sum()
#         sx4 = (x2 * x).sum()
#         sy = y.sum()
#         sxy = (x * y).sum()
#         sx2y = (x2 * y).sum()

#         det = (s1*(sx2*sx4 - sx3*sx3) - sx *
#                (sx*sx4 - sx3*sx2) + sx2*(sx*sx3 - sx2*sx2))
#         safe = jnp.abs(det) > 1e-12

#         inv = jnp.where(safe, 1.0 / jnp.where(safe, det, 1.0), 0.0)
#         b0 = ((sx2*sx4 - sx3*sx3)*sy + (sx2*sx3 - sx*sx4)
#               * sxy + (sx*sx3 - sx2*sx2)*sx2y) * inv
#         b1 = ((sx3*sx2 - sx*sx4)*sy + (s1*sx4 - sx2*sx2)
#               * sxy + (sx*sx2 - s1*sx3)*sx2y) * inv
#         b2 = ((sx*sx3 - sx2*sx2)*sy + (sx*sx2 - s1*sx3)
#               * sxy + (s1*sx2 - sx*sx)*sx2y) * inv

#         continuation = b0 + b1 * S_t + b2 * S_t * S_t
#         exercise = K - S_t
#         do_exercise = (exercise > continuation) & (w > 0)
#         return jnp.where(do_exercise, exercise, cashflow_discounted)

#     # 3. Execute the structured loop without graph unrolling
#     # Runs from 0 up to (n_steps - 1)
#     final_cashflow = jax.lax.fori_loop(
#         0, n_steps - 1, backward_step, initial_cashflow)

#     return jnp.mean(final_cashflow) * df

@njit(parallel=True, fastmath=True)
def longstaff_schwartz_colmajor(S_0, K, tau, r, sigma, seed, n_paths=100_000, n_steps=100):
    """
    Variant of longstaff_schwartz_max_parallel with paths stored transposed:
    paths[t, i] instead of paths[i, t].
    This makes the backward induction's per-timestep read contiguous (stride-1)
    instead of strided, which is much friendlier to cache and SIMD.
    """
    dt = np.float32(tau / n_steps)
    df = np.float32(np.exp(-r * dt))
    S_0_f = np.float32(S_0)
    K_f = np.float32(K)
    drift = np.float32((r - 0.5 * sigma**2) * dt)
    volsdt = np.float32(sigma * np.sqrt(dt))

    # Transposed: time is the SLOW axis, paths is the FAST axis.
    # paths[t, :] is a contiguous block of all paths' values at time t.
    paths = np.empty((n_steps + 1, n_paths), dtype=np.float32)

    # --- 1. Path generation: per-thread RNG ---
    # Note: we still parallelize across paths, but write into paths[j, i] (row j, col i).
    # The write pattern is strided here, but path gen is one-shot so it doesn't matter much.
    for i in prange(n_paths):
        np.random.seed(seed * 1000003 + i * 2654435761)

        paths[0, i] = S_0_f
        price = S_0_f
        for j in range(n_steps):
            z = np.float32(np.random.normal(0.0, 1.0))
            price *= np.float32(np.exp(drift + volsdt * z))
            paths[j + 1, i] = price

    # --- 2. Terminal cashflow ---
    cashflow = np.empty(n_paths, dtype=np.float32)
    for i in prange(n_paths):
        payoff = K_f - paths[n_steps, i]
        cashflow[i] = payoff if payoff > np.float32(0.0) else np.float32(0.0)

    # --- 3. Backward induction: each step now reads paths[t, :] CONTIGUOUSLY ---
    for t in range(n_steps - 1, 0, -1):
        cashflow *= df

        s1, sx, sx2, sx3, sx4 = 0.0, 0.0, 0.0, 0.0, 0.0
        sy, sxy, sx2y = 0.0, 0.0, 0.0

        for i in prange(n_paths):
            S_it = paths[t, i]      # <-- contiguous read across i
            if S_it < K_f:
                x = float(S_it)
                y = float(cashflow[i])
                x2 = x * x
                s1 += 1.0
                sx += x
                sx2 += x2
                sx3 += x2 * x
                sx4 += x2 * x2
                sy += y
                sxy += x * y
                sx2y += x2 * y

        if s1 < 3.0:
            continue

        det = (s1*(sx2*sx4 - sx3*sx3) - sx *
               (sx*sx4 - sx3*sx2) + sx2*(sx*sx3 - sx2*sx2))
        if abs(det) < 1e-12:
            continue
        inv = 1.0 / det

        b0 = ((sx2*sx4 - sx3*sx3)*sy + (sx2*sx3 - sx*sx4)
              * sxy + (sx*sx3 - sx2*sx2)*sx2y) * inv
        b1 = ((sx3*sx2 - sx*sx4)*sy + (s1*sx4 - sx2*sx2)
              * sxy + (sx*sx2 - s1*sx3)*sx2y) * inv
        b2 = ((sx*sx3 - sx2*sx2)*sy + (sx*sx2 - s1*sx3)
              * sxy + (s1*sx2 - sx*sx)*sx2y) * inv

        b0_f, b1_f, b2_f = np.float32(b0), np.float32(b1), np.float32(b2)

        for i in prange(n_paths):
            S_it = paths[t, i]      # <-- contiguous read again
            if S_it < K_f:
                cont = b0_f + b1_f * S_it + b2_f * S_it * S_it
                exer = K_f - S_it
                if exer > cont:
                    cashflow[i] = exer

    total = 0.0
    for i in prange(n_paths):
        total += float(cashflow[i])
    return (total / n_paths) * float(df)


if __name__ == "__main__":
    P_N, T_N = 1_000_000, 10_000
    print(f"--- Running Benchmarks with Paths={P_N}, Steps={T_N} ---")

    # # 1. Standard NumPy
    # t0 = time.time()
    # res_np = longstaff_schwartz(100, 95, 2, 0.03, 0.16, P_N, T_N)
    # print(f"NumPy Target: {res_np:.5f} | Time: {time.time() - t0:.4f}s")
    # 2. Numba Max Parallel
    # t0 = time.time()
    # res_nb = longstaff_schwartz_max_parallel(
    #     100, 95, 2, 0.03, 0.16, 42, P_N, T_N)
    # print(
    #     f"Numba Target: {res_nb:.5f} | Time: {time.time() - t0:.4f}s (Includes 1st compilation)")
    # t0 = time.time()
    # res_nb = longstaff_schwartz_max_parallel(
    #     100, 95, 2, 0.03, 0.16, 42, P_N, T_N)
    # print(f"Numba (Warm): {res_nb:.5f} | Time: {time.time() - t0:.4f}s")

    # # 2b. Numba column-major (transposed paths)
    # t0 = time.time()
    # res_cm = longstaff_schwartz_colmajor(100, 95, 2, 0.03, 0.16, 42, P_N, T_N)
    # print(
    #     f"Numba ColMaj: {res_cm:.5f} | Time: {time.time() - t0:.4f}s (Includes 1st compilation)")
    # t0 = time.time()
    # res_cm = longstaff_schwartz_colmajor(100, 95, 2, 0.03, 0.16, 42, P_N, T_N)
    # print(f"Numba CM (W): {res_cm:.5f} | Time: {time.time() - t0:.4f}s")

    # 3. PyTorch
    t0 = time.time()
    torch_device = "cuda" if torch.cuda.is_available() else (
        "mps" if torch.backends.mps.is_available() else "cpu")
    res_th = longstaff_schwartz_torch(
        100, 95, 2, 0.03, 0.16, P_N, T_N, device=torch_device)
    print(
        f"Torch ({torch_device}): {res_th:.5f} | Time: {time.time() - t0:.4f}s")

    # t0 = time.time()
    # torch_device = "cpu"
    # res_th = longstaff_schwartz_torch(
    #     100, 95, 2, 0.03, 0.16, P_N, T_N, device=torch_device)
    # print(
    #     f"Torch ({torch_device}): {res_th:.5f} | Time: {time.time() - t0:.4f}s")

    # # 4. JAX
    # t0 = time.time()
    # res_jx = longstaff_schwartz_jax_optimized(100, 95, 2, 0.03, 0.16, P_N, T_N)
    # print(
    #     f"JAX Target:   {res_jx:.5f} | Time: {time.time() - t0:.4f}s (Includes 1st compilation)")
    # t0 = time.time()
    # res_jx = longstaff_schwartz_jax_optimized(100, 95, 2, 0.03, 0.16, P_N, T_N)
    # print(f"JAX (Warm):   {res_jx:.5f} | Time: {time.time() - t0:.4f}s")
