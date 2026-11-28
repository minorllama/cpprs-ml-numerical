# BFGS, L-BFGS, and conjugate gradient

BFGS, L-BFGS, and conjugate gradient, all solve smooth, unconstrained minimization problems with a supplied objective and gradient. 
The conjugate gradient implementation here uses the nonlinear Polak–Ribière+ variant. We walk through the basic theory and give and overview of the crate. The source for the material is Nocedal and Wright's [Numerical Optimization](https://www.math.kent.edu/~reichel/courses/optimization/Numerical_Optimization.pdf).

BFGS and L-BFGS are quasi-Newton methods: they use changes in gradients to build an approximation to the inverse Hessian. Recall that Newton's method finds a root of an objective function $f$ by using updates $f(x_n) = f(x_{n-1}) + f(x_{n-1})/f'(x_{n-1})$. For optimization problems, we are looking for roots of the first derivative, and the update now involves the second derivative. Conjugate gradient is a first order methods. 




## The optimization problem

We want a minimizer of $
\min_{x\in\mathbb R^n} f(x).
$ Set $g_k=\nabla f(x_k)$. Every method constructs a search direction $p_k$, chooses a step length $\alpha_k>0$, and updates

$$
x_{k+1}=x_k+\alpha_k p_k.
$$

The Taylor expansion gives:

$$
f(x_k+\alpha p_k)
=f(x_k)+\alpha g_k^\top p_k+o(\alpha).
$$

A direction is a descent direction when $g_k^\top p_k<0$, and sufficiently small positive steps decrease the objective. The three methods differ in how they use past information to construct $p_k$.

For comparison, Newton's method minimizes the local quadratic model

$$
m_k(p)=f(x_k)+g_k^\top p+\frac12p^\top \nabla^2f(x_k)p.
$$

When the Hessian is positive definite, its minimizer satisfies

$$
\nabla^2f(x_k)p_k=-g_k.
$$

BFGS and L-BFGS approximate the inverse Hessian using successive gradients. Nonlinear conjugate gradient combines the current negative gradient with the preceding direction.

## BFGS: Broyden–Fletcher–Goldfarb–Shanno algorithm

### Learning curvature from a step

Define

$$
s_k=x_{k+1}-x_k,\qquad
y_k=g_{k+1}-g_k.
$$

If $f$ is twice continuously differentiable along the step, the fundamental theorem of calculus gives

$$
y_k=
\left(\int_0^1\nabla^2 f(x_k+t s_k)\,dt\right)s_k.
$$

The pair $(s_k,y_k)$ therefore measures how the gradient changes in the direction of the step. BFGS incorporates that observation through the secant equation.

Let $H_k$ denote an approximation to the inverse Hessian. The search direction and desired secant relation are

$$
p_k=-H_kg_k,\qquad H_{k+1}y_k=s_k.
$$

### The update

Set $\rho_k=1/(y_k^\top s_k)$. The inverse BFGS update is

$$
H_{k+1}
=(I-\rho_ks_ky_k^\top)H_k(I-\rho_ky_ks_k^\top)
+\rho_ks_ks_k^\top.
$$

To check the secant relation, multiply by $y_k$. The rightmost factor in the first term sends $y_k$ to zero, while the final term gives

$$
\rho_ks_ks_k^\top y_k=s_k.
$$

The implementation evaluates the equivalent expanded expression

$$
H_{k+1}
=H_k
-\rho_k\bigl(s_ky_k^\top H_k+H_ky_ks_k^\top\bigr)
+\rho_k(1+\rho_ky_k^\top H_ky_k)s_ks_k^\top.
$$

This requires matrix-vector products and outer products, with $O(n^2)$ arithmetic per update.

### Positive definiteness

If $H_k$ is positive definite and $y_k^\top s_k>0$, the update preserves positive definiteness. For any vector $v$, let $w=(I-\rho_ky_ks_k^\top)v$. Then

$$
v^\top H_{k+1}v
=w^\top H_kw+\rho_k(s_k^\top v)^2.
$$

Both terms are nonnegative. If both vanished, positive definiteness would force $w=0$, and $s_k^\top v=0$ would then imply $v=w=0$. Consequently, the expression is positive for nonzero $v$.

This ensures a descent direction whenever $g_k\ne0$:

$$
g_k^\top p_k=-g_k^\top H_kg_k<0.
$$

### One iteration

1. Compute $p_k=-H_kg_k$, starting with $H_0=I$.
2. Choose $\alpha_k$ with the line search.
3. Evaluate $x_{k+1}$ and $g_{k+1}$.
4. Form $s_k,y_k$ and update $H_k$ if their curvature is numerically usable.

The Rust implementation accepts a pair only when

$$
s_k^\top y_k>
10^{-12}\|s_k\|_2\|y_k\|_2
$$

and the reciprocal curvature and scaling quantities are finite and positive. Otherwise it retains the previous approximation. The dense matrix uses $O(n^2)$ storage.

## L-BFGS: Limited-memory BFGS 

L-BFGS represents the inverse Hessian through a short history of curvature pairs. With memory parameter $m$, it keeps the most recent $m$ accepted pairs and discards the oldest when the history fills.

At iteration $k$, let $\mathcal I_k$ be the ordered indices of the retained pairs. These can omit iterations whose curvature pair was rejected. For each stored pair, retain

$$
(s_i,y_i),\qquad \rho_i=\frac1{y_i^\top s_i}.
$$

### The two-loop recursion

The following operations compute the product $H_kg_k$ implicitly.

Start with $q=g_k$. Traverse the stored pairs from newest to oldest:

$$
a_i=\rho_i s_i^\top q,\qquad q\leftarrow q-a_i y_i.
$$

Save every $a_i$ for the second loop. Initialize

$$
r=\gamma_k q,\qquad
\gamma_k=\frac{s_j^\top y_j}{y_j^\top y_j},
$$

where $j$ is the newest retained index. This uses a positive scalar multiple of the identity as the initial inverse Hessian for the retained sequence of BFGS corrections.

Now traverse the same pairs from oldest to newest:

$$
b_i=\rho_i y_i^\top r,\qquad
r\leftarrow r+s_i(a_i-b_i).
$$

Finally set

$$
p_k=-r.
$$

With an empty history, the implementation uses $p_k=-g_k$.

Each loop performs a constant number of vector operations per stored pair. The direction computation and history use $O(mn)$ time and memory. The line search and objective evaluation add their own costs.


While BFGS carries its accumulated matrix approximation forward, L-BFGS reconstructs an implicit approximation from the retained pairs and the current scalar initialization. Increasing $m$ retains more curvature observations and increases storage and direction-computation cost. The Rust API exposes this choice through `Method::Lbfgs { memory: m }`.

## Conjugate gradient

### The quadratic case

Consider $
f(x)=\frac12x^\top Ax-b^\top x,\qquad A=A^\top\succ0.
$, then $g=Ax-b$, and the minimizer solves $Ax=b$. Directions are $A$-conjugate when

$$
p_i^\top A p_j=0\quad(i\ne j).
$$

Along a descent direction, exact minimization gives

$$
\alpha_k=-\frac{g_k^\top p_k}{p_k^\top A p_k}.
$$

This follows by differentiating the quadratic function $\alpha\mapsto f(x_k+\alpha p_k)$.

For classical CG with exact arithmetic and exact line minimization, conjugate directions let the method reach the quadratic minimizer in at most $n$ steps. This finite-termination property relies on the quadratic setting and exact calculations.

### Nonlinear Polak–Ribière+

For a general smooth objective, the implementation starts with $p_0=-g_0$ and uses

$$
\beta_{k+1}^{\mathrm{PR}}
=\frac{g_{k+1}^\top(g_{k+1}-g_k)}{g_k^\top g_k},
\qquad
\beta_{k+1}^{+}=\max(0,\beta_{k+1}^{\mathrm{PR}}),
$$

$$
p_{k+1}=-g_{k+1}+\beta_{k+1}^{+}p_k.
$$

The numerator measures the interaction of the new gradient with the gradient change. A nonpositive coefficient sets the next direction to steepest descent.

For the quadratic problem with exact line minimization, successive gradients are orthogonal. Hence the PR coefficient reduces to

$$
\beta_{k+1}
=\frac{\|g_{k+1}\|_2^2}{\|g_k\|_2^2},
$$

the familiar Fletcher–Reeves coefficient for classical CG.

### Restarts in the Rust implementation

For a nonlinear objective and an inexact line search, the computed directions can lose useful descent. The implementation restarts with $p_{k+1}=-g_{k+1}$ if the proposed direction fails

$$
g_{k+1}^\top p_{k+1}
<-10^{-3}\|g_{k+1}\|_2^2.
$$

It also restarts if the computed coefficient or directional derivative is nonfinite. The recurrence stores a few vectors, so its time and memory costs are $O(n)$ per direction update.

## Strong Wolfe line search

For a chosen direction $p_k$, define

$$
\phi(\alpha)=f(x_k+\alpha p_k),\qquad
\phi'(\alpha)=\nabla f(x_k+\alpha p_k)^\top p_k.
$$

The implementation seeks a step satisfying the strong Wolfe conditions:

$$
\phi(\alpha)\le\phi(0)+c_1\alpha\phi'(0),
$$

$$
|\phi'(\alpha)|\le c_2|\phi'(0)|,\qquad 0<c_1<c_2<1.
$$

The first condition requires decrease relative to the initial slope. The second requires the slope's magnitude to have fallen sufficiently.

The code sets $c_1=10^{-4}$ and uses $c_2=0.9$ for BFGS and L-BFGS, or $c_2=0.1$ for conjugate gradient. It tries $\alpha=1$, expands by doubling when appropriate, and bisects a bracket once one is found. Invalid trial evaluations shrink the bracket.

### Wolfe conditions and BFGS

Because $s_k=\alpha_kp_k$,

$$
s_k^\top y_k
=\alpha_k\bigl(\phi'(\alpha_k)-\phi'(0)\bigr).
$$

The strong curvature condition implies $\phi'(\alpha_k)\ge c_2\phi'(0)$ for a descent direction, giving

$$
s_k^\top y_k
\ge \alpha_k(c_2-1)\phi'(0)>0.
$$

Thus a successful Wolfe search supplies positive curvature in exact arithmetic. The extra numerical threshold protects updates with very small or unreliable curvature.

If a proposed direction is non-descent or nonfinite, the solver clears its accumulated state and uses steepest descent. If a search fails on a direction different from steepest descent, it clears the state and retries along steepest descent with a fresh search budget.

