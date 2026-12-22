# Variable selection for specified regression mixtures

## Missing information and deletion

At the same parameter value and on the same free coordinates let
\(C=E[-\nabla^2\ell_c\mid Y,X]\), \(M=\operatorname{Cov}(\nabla\ell_c\mid
Y,X)\) and \(H=C-M\). Here \(\ell_c\) denotes the complete-data log
likelihood. The comparison that omits \(M\) holds posterior membership
weights fixed in the curvature calculation, not in the original fit.

**Proposition.** Suppose \(H\succ0\). For any full-row-rank restriction
\(R\theta=0\) on the free coordinates, define the centred quadratic
deletion cost at estimate \(\hat\theta\) by
\[
 D_J(R)=\min_{R u=0}(u-\hat\theta)^\top J(u-\hat\theta).
\]
Then \(D_H(R)\le D_C(R)\). In particular, if a single deletion is
favoured under \(C\) at a specified saving in complexity cost, it is
also favoured under \(H\) at the same saving. The converse need not hold.

**Proof.** The feasible set is the same and \(C-H=M\succeq0\).
The inequality holds pointwise and hence at the minima. The multiplier
equations give \(D_J(R)=(R\hat\theta)^\top(RJ^{-1}R^\top)^{-1}
(R\hat\theta)\). For a single coordinate \(j\) with nonzero estimate,
the ratio \(D_C/D_H=(H^{-1})_{jj}/(C^{-1})_{jj}\) can strictly exceed
one, for instance in one dimension with \(0<H<C\). A saving strictly
between the two costs reverses the decision. For fixed displacements,
the discrepancy is precisely the conditional variance of the complete
score in the displacement direction. This last equality concerns a
common displacement, not the difference between two minimised costs.

**Consequence.** Under a regular, correctly specified fixed model with
\(\theta_{0j}=0\), suppose \(H/n\to_p H_0\succ0\), \(C/n\to_p C_0\)
and \(\sqrt n\hat\theta_j\Rightarrow N(0,(H_0^{-1})_{jj})\).
Then \(D_H\Rightarrow\chi^2_1\) and
\(D_C\Rightarrow[(H_0^{-1})_{jj}/(C_0^{-1})_{jj}]\chi^2_1\), by the
displayed formula and Slutsky's theorem. This comparison concerns
one prespecified restriction. It gives neither a uniform tail approximation
at a growing threshold nor an ordering of two adaptive search paths.

## Search and refitting

For \(d=2p\) possible slopes and \(s\) selected slopes compare
\[
 -2\ell(\hat\theta_A)+c_\gamma(s),\qquad
 c_\gamma(s)=s\log n+2\gamma\log {d\choose s},\qquad \gamma\in\{0,1\}.
\]
Only model dimensions common to all masks are omitted. Intercepts
are always retained. The labels BIC and EBIC denote \(\gamma=0\)
and \(1\), respectively. Both rankings use the same refitted candidates.

1. Use the [backward recursion](profile_search.py) down to the empty
   mask. Delete the slope incurring the least profiled quadratic loss
   at each step. Retain the best point along this nested path for each
   cost, then refit both masks. Stopping at the first increase is unsafe:
   the EBIC cost is not necessarily increasing near the full model.
2. From each distinct current winner exchange the two regression
   vectors, masks and weights, leaving family slots fixed. Refit once.
   The Gamma and lognormal start matches conditional means and squared
   coefficients of variation; the Gaussian and Student t start exchanges
   central scales and starts the t with six degrees of freedom. For
   Poisson and NB2 exchange log means and start NB2 dispersion at 0.1.
   These starts change the distribution and are not label equivalences.
3. Recompute the ambient score and observed information at each new
   preferred restricted fit. For a predictor consider all four
   allocations: absent, either component alone, or both. For each
   criterion refit the most promising untried improvement, if any.
   Repeat for up to four rounds. Keep the unrestricted fit and every
   successful refit. Rank by attained unpenalised log likelihood with
   the stated cost, never by the local approximation. An extra
   comparison includes the earlier lasso and Louis candidates as well.

**Profile formula.** Partition an increment into the two slopes \(P\)
and the remaining free coordinates \(F\); all other omitted slopes
stay zero. Write \(g,H\) for the ambient score and negative Hessian
at the restricted fit. Define
\[
 B=H_{PP}-H_{PF}H_{FF}^{-1}H_{FP},\quad
 a=g_P-H_{PF}H_{FF}^{-1}g_F,\quad
 m=\hat\theta_P+B^{-1}a .
\]
If \(H_{FF}, B\succ0\), the quadratic cost of excluding indices \(D\)
within the pair, relative to freeing the pair, is
\(m_D^\top[(B^{-1})_{DD}]^{-1}m_D\), zero for \(D=\varnothing\).
Indeed, minimise \(h^\top Hh-2g^\top h\) over \(h_F\) to obtain
\(h_F=H_{FF}^{-1}(g_F-H_{FP}h_P)\). Substituting and completing the
square gives a quadratic centred at \(m\) in the new pair values.
The multiplier argument above gives the result. Subtract the current
mask's cost and add the difference in complexity costs to screen a move.

The implementation skips unstable blocks. At a numerical nuisance
bound it conditions the search quadratic on that coordinate and allows
it to vary again during refitting. This is a search heuristic, not
regular inference at the boundary. All other fitted nuisance parameters,
mixing weights and intercepts enter the profiling. Failed proposals are
recorded. Keeping earlier likelihoods guarantees non-increase of each
best attained criterion within a run, not better support recovery,
global maximisation or valid inference after selection.
