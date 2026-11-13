# Stage 1. Static deflection

The calculation is a hinged plate: a zero boundary trace, an elastic pillow on a rectangular patch, and a constant transverse load on its own patch. Each node has four degrees of freedom: \(w\), \(w_x\), \(w_y\), \(w_{xy}\).

Main parts of the stage:

1. The grid, the material, the pillow patch and the load patch are collected into the problem data. (see `data.rs`)
2. The fixed hinge degrees of freedom are removed. On the free numbers the system is \(K_{ff} x = b\). (the operator \(K_{ff}\) is assembled by participants 1 and 2)
3. The system is solved by conjugate gradients. The preconditioner is the Jacobi diagonal: \(z_i = r_i / A_{ii}\). (see `pcg.rs`)
4. From the computed field, the moments \(M_x\), \(M_y\), \(M_{xy}\) are recovered at the centre of every rectangle. (see `moments.rs`)
5. Support reactions are the residual of the full system \(Kd - f\) before the boundary unknowns are removed. The residual norm on the free degrees of freedom and the run time are stored beside it.
6. The same calculation runs in one thread and in several threads.

## ReductionAndSolution

Iterative solution, vector reductions, and an independent recovery of second derivatives and moments.

`reduction`:

- `chunk_idx` splits a range into contiguous chunks for the threads.
- `dot` and `norm` compute the inner product and the Euclidean norm.
- `axpy` performs \(y \leftarrow y + a x\).

`pcg`:

- `pcg_solve` solves \(Ax = b\). The operator and the preconditioner are supplied from outside and write into the caller's buffer.
- Stopping rule: \(\lVert b - Ax \rVert_2 \le 10^{-10} + 10^{-8} \lVert b \rVert_2\). The limit is 10000 iterations; exhausting it is an error.
- `compute_residual` recomputes the true residual \(b - Ax\). `stop_check` separates convergence, continuation and a numerical failure.

`moments`:

- `BFSbasis::second_derivatives` returns \((w_{xx}, w_{yy}, w_{xy})\) from the 16 coefficients of one rectangle.
- `BFSbasis::get_moments` turns those derivatives into \((M_x, M_y, M_{xy})\).

## Shared modules

`grid` stores the tensor grid. Lines start at zero and strictly increase. `n_dofs` is four unknowns per node. `element_dofs` returns the 16 numbers of a rectangle: corners counter-clockwise from the lower left, and inside a corner the order \(w\), \(w_x\), \(w_y\), \(w_{xy}\).

`data` stores the problem: the grid, the stiffness \(D\), Poisson's ratio, the surface density, the pillow \(k_s\) and the load \(q\). Patches are given by edge coordinates and lie on grid lines. `stage_one` builds the first dimensionless example. `scale` reduces the problem to the scales \(L_0\), \(D_0\), \(m_0\), \(W_0\).

`errors` defines `ProjectError` and `ProjectResult`: a numerical failure, a size mismatch, an out-of-range index, an input/output error, a parse error, invalid arguments and exhausted iterations.

`io` reads a problem from a text file and from PMF grids in the `grids` directory. A line `grid <path>` takes the lines and `r3_material` from the file; `pillow`, `ks`, `load` and `q` stay in the text. A `.pmf` file by itself describes only the plate: both patches cover the whole domain, \(k_s = 0\), \(q = 0\). `tensor-3x3.pmf` and `tensor-3x3-permuted.pmf` describe the same plate: lines are recovered from node coordinates, not from the numbers in the file, and positive and negative zero are one line. The stage-one result is written to a separate text file, or to standard output when no path is given. A `.pmf` path is rejected as an output location, so the grid is not overwritten. Scales are taken from the current input: \(L_0 = \max(L_x, L_y)\), \(D_0 = D\), \(m_0 = \rho h\), \(W_0 = 1\). After reading, the data are made dimensionless. The result contains the problem, the nodal deflection \(w, w_x, w_y, w_{xy}\), moments at rectangle centres, reactions, the residual, the time and the scales.

## How the calculation is wired

`solver` solves the static problem with a zero hinge trace. It assembles the load, the reduced right-hand side and the free diagonal, calls `pcg_solve`, and returns the full deflection, the moments, the reactions, the residual, the time and the iteration count.

`cli` takes a required input path, an optional output path (without it the result goes to standard output) and an optional thread count (the number of available cores by default), then passes them to the calculation. Input and output details are in the root `README.md`.

`run` in `lib.rs` connects these parts: it reads the problem through `io`, calls `solver` and writes the stage-one result.
