# BFS basis, geometry and the bending-stiffness action

**Author:** Vatuzova Anastasia Valerievna

**Modules:** `src/BfsAndGeometry/bfs.rs`, `src/BfsAndGeometry/bending.rs`

The sixteen global unknown numbers of a rectangle come from the shared `Grid::element_dofs` (`src/grid.rs`).

| Module | Role |
|---|---|
| `bfs.rs` | Hermite polynomials and the 16 BFS basis functions at a point of the reference square |
| `bending.rs` | stiffness matrix of one rectangle and the parallel action of the stiffness of the whole plate |

## 1. Hermite polynomials

`hermite(t)` evaluates four polynomials on the segment \([0, 1]\), together with their first and second derivatives. Index `0` is the left end, index `1` is the right end.

| Function | Formula |
|---|---|
| \(H_0\) | \(1 - 3t^2 + 2t^3\) |
| \(H_1\) | \(3t^2 - 2t^3\) |
| \(G_0\) | \(t - 2t^2 + t^3\) |
| \(G_1\) | \(-t^2 + t^3\) |

## 2. Sixteen BFS functions

`basis_at(ξ, η, h_x, h_y)` builds the 16 BFS functions at a point \((\xi, \eta)\) of the reference square. For each function \(N_r\) it returns:

- the value \(N_r\);
- the derivatives with respect to \(x\) and \(y\);
- the curvature vector \((N_{xx},\ N_{yy},\ 2N_{xy})\).

Slope functions are multiplied by \(h_x\) and \(h_y\). Derivatives in physical coordinates are obtained by dividing by the same sizes.

## 3. Stiffness of one rectangle

Entries of the stiffness matrix:

\[
K_{rs} = \int b(N_r)^{T}\, Q\, b(N_s)\, d\Omega,
\qquad b = (w_{xx},\ w_{yy},\ 2w_{xy}),
\]

\[
Q = D \begin{pmatrix} 1 & \nu & 0 \\ \nu & 1 & 0 \\ 0 & 0 & \dfrac{1-\nu}{2} \end{pmatrix}.
\]

The integral is taken at \(4 \times 4\) Gauss points. For bicubic functions this quadrature is exact.

- `bending_matrix` returns the \(16 \times 16\) matrix and its diagonal.
- `element_bending_action` computes \(K_e u_e\) at the same Gauss points without storing the matrix.

## 4. The whole plate

- `bending_action` adds \(Ku\) into the output vector.
- `bending_diagonal` adds the diagonal of \(K\) into the output vector.

Rectangles are split into chunks through Rayon. Each chunk writes into its own buffer, then the buffers are summed, so two threads never write the same cell.

Force, pillow and constraints are not part of these functions.

## 5. What is checked

- Hermite polynomial values at the ends of the segment;
- the field \(1 + 2x + 3y + 4xy\) on the rectangle \([0, 2] \times [0, 1]\);
- a bicubic polynomial;
- continuity of \(w\), \(w_x\), \(w_y\) across elements of different widths;
- values on the unit square: \(K_{00} = \dfrac{2064}{175}\), \(K_{04} = -\dfrac{1014}{175}\), \(K_{01} = \dfrac{121}{35}\);
- the fields \(w = 1\), \(w = x\) and \(w = y\) give a vector close to zero after multiplication by \(K\);
- the stored matrix and the Gauss-point evaluation agree;
- one thread and several threads differ by at most \(10^{-7}\) relatively.
