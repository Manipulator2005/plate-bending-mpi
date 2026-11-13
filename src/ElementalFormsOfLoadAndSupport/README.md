# Element forms of the load and the support, boundary conditions, assembly and reactions

**Author:** Pimenova Ksenia Olegovna

**Modules:** `src/ElementalFormsOfLoadAndSupport/`: `bc.rs`, `load.rs`, `support.rs`, `operator.rs`, `parallel.rs`, `free.rs`, `reactions.rs`.

| Module | Role |
|---|---|
| `bc.rs` | hinge mask: which numbers are fixed and which are free |
| `load.rs` | right-hand side of a distributed load |
| `support.rs` | elastic pillow |
| `operator.rs` | full stiffness: bending plus the pillow |
| `parallel.rs` | parallel assembly without races |
| `free.rs` | reduced system on the free numbers, for the solver |
| `reactions.rs` | support reactions and the force balance |

## 1. Boundary conditions (`bc.rs`)

Node components are stored in order:

| Offset | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| Component | \(w\) | \(w_x\) | \(w_y\) | \(w_{xy}\) |

The hinge fixes components as follows:

| Where | Fixed | Free |
|---|---|---|
| left and right edges | \(w\), \(w_y\) | \(w_x\), \(w_{xy}\) |
| bottom and top edges | \(w\), \(w_x\) | \(w_y\), \(w_{xy}\) |
| corner | \(w\), \(w_x\), \(w_y\) | \(w_{xy}\) |
| interior | — | all four |

\(w_{xy}\) is never fixed. On the first grid this gives 64 free numbers and 36 fixed ones.

**Functions and types**

- `hinge_mask` sets every prescribed value to zero.
- `hinge_mask_with_trace` takes `trace(x, y) -> [w, w_x, w_y, w_xy]` and fills `dc` only for the components that are actually fixed.
- `BoundaryMask` stores the lists `free` and `fixed`, the values `dc`, and the inverse maps `free_index` and `fixed_index` (`Place::Absent` and `Place::At`).
- `is_free`, `is_fixed`, `free_position`, `fixed_position`, `expand` and `restrict` expand a short vector of free unknowns into the full vector and back.

## 2. Load right-hand side (`load.rs`)

`assemble_load(grid, patch, q, f)` adds into `f` the contribution of a distributed load \(q(x, y)\) on the rectangular patch `patch`. It uses the same \(4 \times 4\) quadrature as the stiffness:

\[
f_r \leftarrow f_r + \sum_{a,b} \omega_a\, \omega_b\, h_x\, h_y\, q(x_a, y_b)\, N_r(\xi_a, \eta_b).
\]

Assembly walks the elements inside the patch, in parallel through `parallel_accumulate`.

**Example.** One loaded rectangle \(i = 1\), \(j = 2\) with \(h_x = 0.3\), \(h_y = 0.25\), \(q = 1\) produces the sixteen tabulated local components, and the sum of the four deflection components equals the area \(0.075\).

## 3. Pillow (`support.rs`)

The pillow adds the term \(\displaystyle\int k_s\, N_r N_s\, d\Omega\) to the stiffness matrix and does not use derivatives.

- `support_action` builds the deflection \(w = \sum_s u_s N_s\) at each Gauss point and adds \(\omega\, h_x h_y\, k_s\, w\, N_r\) to the local components.
- `support_diagonal` adds \(\omega\, h_x h_y\, k_s\, N_r^2\).

**Properties**

- On a flat lift \(w = 1\) the pillow action equals \(k_s\) times the force vector of \(q = 1\) on the same patch.
- The diagonal is strictly positive on the pillow and zero outside it.
- With \(k_s = 0\) the pillow does not change the result.

## 4. Full stiffness (`operator.rs`)

- `apply_k` clears the output vector, calls `bending_action`, then `support_action`.
- `apply_k_diagonal` adds the bending and pillow diagonals in the same way.

Both functions check vector lengths and return an error on a mismatch.

## 5. Parallel assembly (`parallel.rs`)

`parallel_accumulate(elements, n_dofs, accumulate)`:

1. Rayon splits the element list into chunks;
2. each chunk writes into its own local buffer of length `n_dofs`;
3. the buffers are summed entry by entry.

This removes the race on a shared vector. One thread and several threads differ by at most \(10^{-7}\) relatively.

The function is used by `assemble_load`, `support_action` and `support_diagonal`.

## 6. Reduced system (`free.rs`)

The module gives the solver three operations.

| Function | What it does |
|---|---|
| `apply_free` | applies \(K_{ff}\) to a short vector: expands it to the full vector (free values come from `x_short`, fixed values are zero), calls `apply_k` and keeps only the free components |
| `reduced_rhs` | assembles \(f_f - K_{fc}\, d_c\): builds a full vector with zeros on free numbers and `dc` on fixed ones, computes \(K u_{\text{full}}\), subtracts it from \(f_{\text{full}}\) and keeps the free components |
| `free_diagonal` | copies the free part of the full diagonal; every value is positive |

On fixed numbers `apply_free` uses zeros, not `dc`, so \(K_{fc}\, d_c\) is not subtracted twice. With \(d_c = 0\), `reduced_rhs` matches \(f\) on the free numbers.

## 7. Reactions and balance (`reactions.rs`)

`reactions` returns \(r = K d - f\) for the full vector. On free numbers \(r\) is small (the solver residual). On fixed numbers it is the support reaction.

| Function | What it computes |
|---|---|
| `total_lateral_force` | the sum of the \(w\) components only (positions 0, 4, 8, …) |
| `pillow_integral` | \(\displaystyle\int k_s\, w\, d\Omega\) with the same quadrature as the pillow matrix |
| `load_integral` | \(\displaystyle\int q\, d\Omega\) |
| `balance_residual` | \(\displaystyle\sum r_w - \Bigl(\int k_s\, w\, d\Omega - \int q\, d\Omega\Bigr)\) |

The balance holds on an exact solution.

**Checked**

- for \(d = 0\) the sum of the \(w\) components of the reaction equals \(-\displaystyle\int q\, d\Omega\);
- for a flat lift \(w = 1\) it equals \(k_s \cdot S_{\text{pillow}} - \displaystyle\int q\, d\Omega\), where \(S_{\text{pillow}}\) is the pillow area;
- for arbitrary \(d\) the balance holds to \(10^{-12}\).

## 8. Tests

Every module above is covered by tests:

- counts of free and fixed numbers;
- no fixed \(w_{xy}\);
- the force table;
- symmetry of the bending and pillow operators;
- linearity of `apply_free`;
- agreement of `reduced_rhs` with a manual subtraction of \(K_{fc}\, d_c\);
- a positive diagonal;
- parallel and sequential assembly;
- the transverse-force balance.
