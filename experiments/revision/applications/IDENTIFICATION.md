# Identification in the two applications

Consider a fixed pair with constant mixing weight \(0<w<1\), one atom
of each specified family, finite regression coefficients and strictly
positive finite nuisance parameters. Include the intercept in \(x\).
Require the design of each regression to have full column rank, or, for
random covariates, \(X^\top d=0\) almost surely only for \(d=0\).
The conclusion concerns equality of **conditional distributions**, not
the ability to estimate a conditional distribution at every design point
from one response. It does not require continuous covariates.

**Proposition.** The Poisson–NB2 and log-logistic–inverse Weibull
regressions below are identifiable in their respective fixed pairs.
Ordering by family removes label ambiguity. At an interior parameter,
the expected information of either model is positive definite for a
full-rank fixed design. For random designs the latter conclusion also
requires finite information.

**Poisson and NB2.** Fix \(x\). Write the Poisson mean as \(m>0\),
the NB2 mean as \(u>0\), its size as \(r=1/\alpha>0\) and
\(q=u/(r+u)\). Its variance is \(u+\alpha u^2\). For \(j\geq0\),
\[
 p_j=w a_j+(1-w)b_j,\quad a_j=e^{-m}m^j/j!,\quad
 b_j=\frac{\Gamma(j+r)}{\Gamma(r)j!}(1-q)^r q^j .
\]
The ratio of successive terms of \(a_j/b_j\) is \(m/[q(j+r)]\),
which tends to zero. Thus \(a_j/b_j=o(j^{-d})\) for every fixed
\(d>0\), by eventual geometric decay. Since \(b_{j+1}/b_j=q(j+r)/(j+1)\),
\[
 q=\lim_{j\to\infty}p_{j+1}/p_j,\qquad
 r=1+\lim_{j\to\infty}(j+1)\{p_{j+1}/(q p_j)-1\}.
\]
It follows that \(u=rq/(1-q)\) and \(1-w=\lim p_j/b_j\).
Subtracting the identified NB2 mass leaves \(w a_j\), which determines
\(m\). The log links identify the linear predictors, even at points
where the two means coincide. The Poisson limit \(\alpha=0\) is excluded.

For the information assertion, a direction of zero information makes the
directional derivative of each \(p_j\) vanish. Divide by \(b_j\).
The Poisson terms, including their first derivatives, tend to zero.
The remaining expression, up to \(o(1)\), is
\[
 -\dot w+(1-w)\left[\dot q\{j/q-r/(1-q)\}
 +\dot r\left\{\log(1-q)+\sum_{i=0}^{j-1}(r+i)^{-1}\right\}\right].
\]
The sum is \(\log j+O(1)\) by integral comparison. Dividing first by
\(j\), then by \(\log j\) after removing the linear term, gives
\(\dot q=\dot r=0\); taking the limit gives \(\dot w=0\).
The derivative of the residual Poisson mass at zero gives \(\dot m=0\).

**Log-logistic and inverse Weibull.** The regressions model the locations
of \(\log Y\) with logistic and maximum-type Gumbel errors. Put
\(a=\exp(x^\top\beta_1)\), \(b=\exp(x^\top\beta_2)\),
\(p=1/\sigma_1>0\), \(q=1/\sigma_2>0\). The conditional distribution
function on \(y>0\) is
\[
 H(y)=w\frac{(y/a)^p}{1+(y/a)^p}+(1-w)\exp\{-(b/y)^q\}.
\]
The second term is smaller than every positive power of \(y\) as
\(y\downarrow0\). The geometric expansion of the first gives
\(H(y)=Ay^p-By^{2p}+O(y^{3p})\), where \(A=w a^{-p}\) and
\(B=w a^{-2p}\). Hence
\[
 p=\lim_{y\downarrow0}\frac{\log H(y)}{\log y},\qquad
 A=\lim_{y\downarrow0}y^{-p}H(y),\qquad
 B=\lim_{y\downarrow0}y^{-2p}\{Ay^p-H(y)\}.
\]
Thus \(w=A^2/B\) and \(a=(A/B)^{1/p}\). After subtraction and division
by \(1-w\), the remaining distribution function \(G\) satisfies
\(\log[-\log G(y)]=q\log b-q\log y\), which identifies \(q,b\).

For a null information direction the derivative of the density vanishes
almost everywhere, hence everywhere by continuity. The derivative of the
distribution function is constant in \(y\) and vanishes at zero by its
explicit formula. The derivative of the inverse Weibull term still decays
faster than any power at zero. Differentiating the geometric expansion
gives
\[
 0=y^p(\dot A+A\dot p\log y)
   -y^{2p}(\dot B+2B\dot p\log y)+O(y^{3p}(1+|\log y|)).
\]
Successive division by \(y^p\log y,y^p,y^{2p}\), removing identified
terms, yields \(\dot p=\dot A=\dot B=0\). Inverting the smooth formulas
above gives \(\dot a=\dot w=0\), and the residual affine identity gives
\(\dot q=\dot b=0\). For finite means require \(p,q>1\), as enforced by
the software. Each mean is then its scale times a constant depending
only on shape. Thus slopes are also log-mean slopes; the intercepts
are not in general log-mean intercepts.

**From conditional laws to regressions.** In both cases equality at
each design row (almost surely for random design) identifies both
linear predictors by the preceding calculations. The rank assumption
identifies the coefficients. Likewise a zero total expected squared
directional score implies zero conditional squared score at every row
(almost surely). The derivative arguments and rank remove every
direction. At fixed finite design points complete-data score second
moments are finite: the NB2 mass has geometric tails, logistic errors
have exponential tails, and for a standard maximum Gumbel error \(Z\),
\(e^{-Z}\) is exponential, with finite moments even after multiplication
by powers of \(|Z|\). Conditional expectation of the complete score
cannot increase its second moment. This proves the information assertion.

The results concern the idealised count and continuous laws, without
clipped links, variance collapse, heaping or censoring. For ideal
rounding to fixed-width bins extending to infinity, equality of all bin
probabilities also identifies the continuous pair: it gives equality
of the distribution functions along an unbounded sequence of bin edges.
For sufficiently large \(y\), their difference has an absolutely
convergent expansion in powers \(y^{-s}\) with exponents in the union
of the positive integer multiples of the four shapes (geometric and
exponential series). Each bounded interval contains finitely many
exponents. A first nonzero coefficient would preclude zeros along the
sequence, by dividing by its power and applying dominated convergence.
Hence the functions agree on a tail and, by real analyticity, everywhere
on \(y>0\). This does not justify treating rounded density scores as exact
bin likelihoods. None of these proofs establishes identification for an
arbitrary larger family library, a unique sample maximum, independence
of survey participants or validity of inference after model selection.
