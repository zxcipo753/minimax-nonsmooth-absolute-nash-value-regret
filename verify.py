#!/usr/bin/env python3
"""Finite tests for the accompanying one-payment game bounds.

All tests are deterministic. The geometric and sampling tests for the
anytime policy use exact rationals. The probe and path suite also uses
floating-point square roots, logarithms and exponentials. No files or
external packages are required.
"""
from collections import defaultdict
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations, product
from math import ceil, exp, floor, isclose, log, log1p, prod, sqrt


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def pos(x):
    return max(F(0), x)


def lgceil(n):
    return (n - 1).bit_length()


def depth_index(t, ell):
    n = 1
    while n**ell * t < 1:
        n *= 2
    return n


class Constants:
    def __init__(self, d, tight=True):
        self.d = d
        self.L = 128*d
        self.r = F(1, 2**12*d*d*self.L)
        self.eta = self.r / 2**16
        self.beta = self.eta / (2**12*d)
        self.k = F(1, 64)
        self.delta = self.k**3 / (16*d)
        self.Q = 128*d*(1 if tight else d) / self.beta
        self.B = 32*d*self.Q*(d/self.delta)**2
        self.C = 2**10*d*d / self.beta
        self.ell = 1 / (1024*self.C)
        self.U = 2**16*d*self.C
        self.G = 2*self.L*self.B + 4*d*d
        self.c = self.eta*self.ell**6 / (2**48*d*d*self.U**2)
        self.R = 2**16*self.G / self.c
        self.P = 2**14*self.R / self.eta**2
        self.prefactor = 2**20*(d+6)**2*self.L*self.P**2


def parameters(tight=False):
    # Exact sum of the directional second moment strip majorant.
    t = F(1, 3)
    sums = (1/(1-t), t/(1-t)**2, t*(1+t)/(1-t)**3)
    square_sum = sum(a*b for a, b in zip((144, 192, 64), sums))
    check(16 + square_sum/2 == 244 <= 256, "log-concave strip sum")
    for d in range(2, 257):
        p = Constants(d, tight)
        a = F(2, d+6)
        rho = 1-a
        check(a*(3+F(d, 2)) == 1 and d*a < 2, "bandwidth powers")
        check(rho == F(d+4, d+6) >= F(3, 4), "time exponent")
        check(a < 1+F(2*(d+2), d+6), "log improvement")
        check(1-a >= F(1, 2)+a, "score order")
        if tight:
            check(p.G == 2**111*d**11+4*d*d, "smaller tilt range")
            check(p.P == 2**731*d**61*p.G <= 2**843*d**72, "reduced budget")
            check(p.prefactor <= 2**1713*(d+6)**2*d**145 <= 2**1717*d**147,
                  "polynomial including the quadratic prefactor")
        else:
            check(p.G == 2**111*d**12+4*d*d, "expanded volume factor")
        check(p.c == F(1, 2**631*d**55), "expanded packing factor")
        check(p.P == 2**731*d**61*p.G <= 2**843*d**73, "polynomial budget")
        check(p.prefactor <= 2**1713*(d+6)**2*d**147, "final polynomial")
        check(p.P**2 >= 1024*d*d/p.beta and p.R >= 4, "grid constants")
        check(64*p.L*d*d*p.r < F(1, 2), "good density ratio")
        check(d*(4+8*d) < 8**p.L, "discarded density")
        check(32*p.eta/p.r < F(1, 32) and p.eta <= p.r/8, "secant")
        check(p.eta/4+16*p.eta/1024+64*d*p.beta < p.eta, "induction")
        check(4*d*p.beta <= 4*d*p.r and 8*p.beta < 1, "extension")
        check(2+224*d*d/p.beta <= p.C/4, "section growth")
        check(2*p.k == F(1, 32) and 16*d*p.delta == p.k**3, "moments")
        check(2*(32+12*d/p.beta) <= p.Q, "two tilt blocks")
        check(F(2, 5) >= F(1, 4), "entropy coercivity")
        check((1-F(1, d))**d/2 >= F(1, 8), "translated mass")
        check(F(1, 2*d) + (1-F(1, d)) == 1-F(1, 2*d), "slack")
        check(d+1 <= 4**d and 8*2*4*8 == 512, "potential constants")
        check(32*512*d*d*p.eta/(2**24*d*d) == p.eta/1024, "bias")
        check(12*d-p.L//4 == -20*d, "boundary slab decay")
        check(6*2**(12*d) <= 2**(15*d), "summed boundary slabs")
        check(2**d*(2**15*p.G)**d == (p.R*p.c)**d, "all corner factors")
        check(F(p.L*(p.L-1)**2, p.L-2) <= 2*p.L**2, "score variance")
        # Replace sqrt(d) by d and use 1 <= Hh and sqrt(H)/h <= Hh.
        epoch = (1+24*p.r+2*(8*d+1)+16*(d+6)
                 +(F(d*d, 2)+2*d+32*d*d)*p.L+2+4+1)
        check(epoch <= 2**8*(d+6)**2*p.L, "epoch payment")
        check(16*(d+6) * F(1, 256*(d+6)) == F(1, 16), "anytime sum")
        check(2**12*8*2 <= 2**20, "dyadic conversion")
        for n in (1, 2, 4, 32, 2**15):
            c, ell, outer = p.C*n, p.ell/n, p.U*n
            check(80*c*ell**2 < 1 and 16*c*(ell+ell**2) < 1
                  and 32*c*ell < 1, "two-way section inclusions")
            check(2*c <= 128*c/32 and 1+p.eta*(c+1) <= 256*c/32,
                  "quarter-section acceptance")
            check(512*c+p.eta*(8192*c+1) <= 2**16*c, "accepted outer bound")
            # nu and tau divided by xi. xi >= psi(V)/outer.
            nu = p.eta*ell**2/(2**26*d*d*n*outer)
            tau = nu*ell**2/2**12
            check(nu*outer <= ell**2 and tau <= ell**2, "neighbor reach")
            check(65*tau/ell**2 <= nu/16, "unequal box separation")
            check(2*nu*outer/ell**2 <= p.eta/(2**24*d*d*2*n),
                  "transfer to target, worst index ratio")
            check(F(n, 2)**10*ell**2*tau/outer == p.c*n, "charge")
            check(n**d >= n*n, "label weights")
            check(3+lgceil(d)+p.L*lgceil(n) <= 2*p.L*n, "temperature count")


def budgets(tight=False):
    for j in range(64):
        check((1+j)**2 <= 4*2**j, "dyadic tail majorant")
    # Construct H=2^j by exact integer comparisons and verify the finest
    # bandwidth. Some cases go beyond the first nontrivial depth slab.
    for d in (2, 3, 4, 7, 16, 33, 64):
        p = Constants(d, tight)
        base = int(p.P)**d
        check(base == p.P**d, "integer budget")
        for m in (9, 25, 61, p.L+4 if d <= 7 else 70):
            h = F(1, 4**m)
            check(h <= F(1, 256*(d+6)), "horizon margin")
            target = base << (m*(d+6))
            j = target.bit_length()-1
            while (1 << j) < target*(1+j):
                j += 1
            H = 1 << j
            confidence = lgceil(2*H)
            check(confidence == j+1, "integer logarithm")
            check(target*confidence <= H < (target << (d+6))*confidence,
                  "finest feasible grid")
            check(H*h >= d and H*h**4 >= 1, "potential and score budget")
            check(H*H >= 2**(2*m*(d+6)), "activation")
            b = 8*d*h
            N = depth_index(b/2, p.L)
            check(N**p.L*h <= 2**p.L, "largest depth index")
            M = int(p.R)**d << (m*d)
            mesh = p.beta*h/(64*d*N)
            grid = (8*d/mesh)**d
            check(N*N <= M and grid <= H*H, "grid and cap")
            check(H*h**3 >= 2**14*p.eta**-2*M*confidence, "measurement cost")
            for n in {1, 2, N}:
                bound = 4*M/(h*n*n)
                gamma = p.eta*h/(4*n)
                check(H*gamma*gamma/(8*bound) >= 32*confidence, "tail exponent")
                check((F(1, 8)-2*p.r*h/n)/(1-p.r*h/n) >= F(1, 16),
                      "secant lower")
            check(2*H**3*(H+1)**2 <= 1 << (32*confidence), "all prefixes")
            for depth in (b-p.beta*h/(2*N), b, 2*b, F(1, 2), F(1)):
                n = depth_index(depth, p.L)
                check(depth-b+p.beta*h/N >= p.beta*h/(4*n), "inner margin")
                check(n <= N and d*mesh <= p.beta*h/(64*n), "lattice radius")
                for other in (depth/2, min(2*depth, 1)):
                    index = depth_index(other, p.L)
                    check(index <= 2*n and n <= 2*index, "index stability")
            check((1-2*p.beta*h/N)*(1-b+p.beta*h/N)
                  <= 1-b-p.beta*h/(2*N), "inward grid rounding")


def radial_and_kernel():
    # A nonsymmetric trapezoid containing the unit disk, inside 2B.
    vertices = ((-1, -1), (1, -1), (1, 1), (-1, F(3, 2)))
    def gauge(x, y):
        return max(x, -x, -y, (x+4*y)/5)

    def support(gx, gy):
        return max(gx*x+gy*y for x, y in vertices)

    check(support(0, 1) != support(0, -1), "asymmetry")
    for x, y in vertices:
        check(x*x+y*y <= 4, "outer disk")
    for u, v in product(range(-4, 5), repeat=2):
        check(support(u, v)**2 >= u*u+v*v, "inner disk support")

    p = Constants(3)
    r, eta, L = p.r, p.eta, p.L
    # For normalized coordinate V, E|V|^j = L*Beta(j+1,L).
    # Check the score against each monomial on both signed halves.
    for exponent in (256, 384, 1024):
        for j in range(1, 24):
            derivative = (j*exponent*prod(range(1, j))
                          * F(1, prod(range(exponent, exponent+j))))
            score = (exponent*(exponent-1)*prod(range(1, j+1))
                     * F(1, prod(range(exponent-1, exponent+j))))
            check(score == derivative, "integrated monomial derivative")
            check((1+(-1)**(j+1))*score == (1+(-1)**(j-1))*derivative,
                  "signed kernel derivative")
    power = 16

    def data(z):
        x, y, v = z
        u = (x+4*y)/5
        value = F(1, 2)+(u**power-v**power+u*v)/8
        dx = (power*u**(power-1)+v)/40
        dy = 4*dx
        dv = (u-power*v**(power-1))/8
        scale = h*(4+x*dx+y*dy-v*dv)
        depth = 1-max(gauge(x, y), abs(v))
        return value, scale, depth_index(depth, L), (dx, dy, dv)

    def inward(z, row, step):
        return tuple(u*(1-h*step if (i < 2) == row else 1)
                     for i, u in enumerate(z))

    seen = set()
    for m in (11, 201):
        h = F(1, 4**m)
        b = 8*3*h
        for X, Y in vertices + ((0, 0),):
            for v in (F(-1), F(0), F(1, 3), F(1)):
                z = tuple(e*(1-b) for e in (X, Y, v))
                val, A, n, (dx, dy, dv) = data(z)
                seen.add(n)
                x, y, col = z
                check(x*dx+y*dy >= support(dx, dy)-1, "row polar inequality")
                check(-col*dv >= abs(dv)-1, "column polar inequality")
                check(0 <= val <= 1 and A >= 2*h, "bounded test field")
                for step in {r/n, r}:
                    left = data(inward(z, True, step))
                    right = data(inward(z, False, step))
                    lerr = eta*left[1]/left[2]
                    rerr = eta*right[1]/right[2]
                    diff = right[0]-left[0]
                    if step == r/n:
                        both = data(tuple(w*(1-h*step) for w in z))
                        check(step*(both[1]-4*h)/(1-h*step) <= diff
                              <= step*(A-4*h), "asymmetric secant")
                        check(A/32 <= 4*h+(diff-lerr-rerr)/step and
                              4*h+(diff+lerr+rerr)/step <= 2*A, "proxy extremals")
                    if step == r:
                        check(diff+8*r*h >= max(lerr, rerr), "fixed cross contraction")
    check(seen == {1, 2, 4}, "nonconstant depth regimes")


def potential():
    # D=2. On the square the defect of a centered saddle field
    # 1/2+a|x|-b|y| is a|x|+b|y|. Inclusion-exclusion integrates both
    # the section and the clipped potential over its four quadrants.
    def truncated(a, b, W, order):
        slopes = [c for c in (a, b) if c]
        k = len(slopes)
        numerator = sum((-1)**sum(mask)*pos(W-sum(c*t for c, t in
                        zip(slopes, mask)))**(order+k)
                        for mask in product((0, 1), repeat=k))
        return (4*numerator/(prod(slopes)*prod(range(order+1, order+k+1))
                             * W**order))

    def psi_power(volume, v0):
        return min(volume/v0, v0/volume)

    h, H = F(1, 256), 2048
    A = 4*h
    a = b = F(0)
    groups = set()
    positive = above = below = 0
    for i in range(1, H+1):
        W = A
        while W < A+2*h*(i-1)/H:
            W *= 2
        groups.add(W)
        V = truncated(a, b, A, 0)
        large = truncated(a, b, W, 0)
        before = truncated(a, b, W, 1)
        check(0 < V <= large <= 16*V and large/3 <= before <= large,
              "clipped integral volumes")
        check(psi_power(V, h) <= 16*psi_power(before, h), "volume weighting")
        above += V > h
        below += V < h
        u, v = ((F(1, 2), F(1, 4)) if i % 3 else (F(1, 4), F(1, 2)))
        # Vertices of a*x+b*y <= A in the first quadrant of [0,1]^2.
        candidates = [(F(0), F(0))]
        for x in (F(0), F(1)):
            if a*x <= A:
                candidates.append((x, min(F(1), (A-a*x)/b) if b else F(1)))
        for y in (F(0), F(1)):
            if b*y <= A:
                candidates.append((min(F(1), (A-b*y)/a) if a else F(1), y))
        x, y = max(candidates, key=lambda xy: u*xy[0]+v*xy[1])
        J = (u*x+v*y)/4
        positive += J > 0
        for dx, dy in candidates:
            ex, ey = x/4+dx/2, y/4+dy/2
            check(a*ex+b*ey <= 3*W/4 and u*ex+v*ey >= J, "translated cap")
        a += u/H
        b += v/H
        after = truncated(a, b, W, 1)
        check(0 < after <= before and 8*H*W*(before-after) >= J*before,
              "exact relative drop")
    check(above and below and positive == H and sum(groups) <= 8*A,
          "both volume regimes")
    for d in range(2, 33):
        # Exact rational logarithmic-scale integrals when v/v0=q^(2D).
        for j in range(-15, 15):
            q, s = F(2)**j, F(2)**(j+1)
            integral = 2*d*(s-q if s <= 1 else 1/q-1/s)
            check(min(s, 1/s)*(1-(q/s)**(2*d)) <= integral, "weighted telescoping")
        for n in (4, 8, 64):
            wall = lambda x: pos(1-n*(1-abs(x)))
            check(wall(1) == 1 and wall(F(3, 4)) == 0
                  and wall(F(1, 2*d)) == 0, "boundary obstruction")


def tilt_cancellation():
    # In the two-point Gibbs equations the tilt is a payoff difference
    # plus temperature times a log odds. Compare formal coefficients of
    # 1, logit(mu), logit(mu'), logit(nu), logit(nu') without evaluating logs.
    cost = ((F(2, 7), F(7, 8)), (F(3, 4), F(1, 5)))
    mixed = cost[1][1]-cost[0][1]-cost[1][0]+cost[0][0]
    check(mixed != 0, "genuine interaction")
    a = F(1, 11)
    for p, pp, q, qq in product((F(1, 8), F(1, 3), F(3, 4), F(7, 8)), repeat=4):
        dx, dy = p-pp, q-qq
        rg = lambda v: sum(z*(cost[1][j]-cost[0][j])
                           for j, z in enumerate((1-v, v)))
        cg = lambda u: sum(z*(cost[j][0]-cost[j][1])
                           for j, z in enumerate((1-u, u)))
        row = (rg(q)-rg(qq), a, -a, 0, 0)
        col = (cg(p)-cg(pp), 0, 0, a, -a)
        tilt = tuple(dx*x+dy*y for x, y in zip(row, col))
        check(tilt == (0, a*dx, -a*dx, a*dy, -a*dy), "Gibbs cancellation")
        if dx*dy:
            check(dx*row[0]-dy*col[0] != 0, "wrong sign exposed")
        # Rational triangular divergence minorant for symmetrized KL.
        tri = 2*dx*dx*(1/(p+pp)+1/(2-p-pp))
        bracket = p*(1-p)+pp*(1-pp)+dx*dx/2
        check(dx*dx <= tri*bracket/2, "centered tilt test")


def last_mode():
    # Enumerate increments and all possible sign decisions. Use the least
    # prefix error and the least reset-interval cost realizing the record.
    for n in (1, 2, 3, 4, 5):
        for diffs in product((-1, 0, 1), repeat=n):
            sums = [0]
            for x in diffs:
                sums.append(sums[-1]+x)
            for modes in product((-1, 1), repeat=n):
                err, fee, start = 0, 0, 0
                for t, mode in enumerate(modes):
                    if not t or mode != modes[t-1]:
                        start = t
                    err = max(err, -mode*sums[t])
                    fee = max(fee, mode*(sums[t+1]-sums[start]))
                check(abs(sums[-1]) <= err+1+fee, "final interval")


def weighted_measurements():
    for d in range(2, 257):
        for p in range(1, d):
            q = d-p
            check((p+1)*(q+1) <= 2**d, "product-simplex label count")
        check((2*d)**(2*d) <= (2*d)**(2*(d+6)), "simplex prefactor")
    for block in range(1, 65):
        for u in ((F(-1),)*block, (F(1),)*block,
                  tuple(F((7*i)%31-15, 15) for i in range(block))):
            weights = [(1+x)/(2*block) for x in u]
            weights = [1-sum(weights)] + weights
            check(min(weights) >= 0 and sum(weights) == 1, "simplex probabilities")
            for axis in range(block):
                mean = sum(w*(2*block*int(axis+1 == j)-1)
                           for j, w in enumerate(weights))
                check(mean == u[axis], "simplex barycenter")

    # Adjacent boxes share corners on a face. One probability event per label.
    h = F(1, 64)
    boxes = ((F(-1, 4), 2), (F(1, 4), 4), (F(3, 4), 8))
    labels = []
    for j, (center, n) in enumerate(boxes):
        for signs in product((-1, 1), repeat=3):
            a, b, c = signs
            point = (center+F(a, 4), F(b, 4)-F(a, 8)-center/2, F(c, 3))
            labels.append((j, n*n, signs, point))
    total = sum(record[1] for record in labels)
    check(len({record[-1] for record in labels}) < len(labels), "coincident labels")
    probabilities = [h*rec[1]/total for rec in labels]
    check(sum(probabilities) == h, "measurement mass")

    def field(x, y, v):
        return F(1, 2)+(x+2*y-v)/16+(x-y)*v/16

    for j, (center, n) in enumerate(boxes):
        for u, w, v in product((F(-1), F(2, 7), F(3, 5)), repeat=3):
            x, y, col = center+u/4, w/4-u/8-center/2, v/3
            factors = []
            for k, weight, signs, point in labels:
                if k != j:
                    factors.append(F(0))
                else:
                    factors.append(prod((1+a*b)/2 for a, b in zip(signs, (u, w, v))))
            check(sum(factors) == 1 and min(factors) >= 0, "tensor weights")
            payments = [field(*rec[-1]) for rec in labels]
            check(min(payments) >= 0 and max(payments) <= 1, "payment bounds")
            guesses = [f*y/q for f, y, q in zip(factors, payments, probabilities)]
            mean = sum(g*q for g, q in zip(guesses, probabilities))
            second = sum(g*g*q for g, q in zip(guesses, probabilities))
            check(mean == field(x, y, col), "affine and bilinear reproduction")
            for target_index in (n//2, n, 2*n):
                bound = 4*total/(h*target_index**2)
                check(max(guesses) <= bound and second <= bound*mean,
                      "weighted range and second moment")
            check(all(k == j or g == 0 for g, (k, _, _, _) in zip(guesses, labels)),
                  "duplicate label isolation")

    # The first full conditional-gradient step has bounded suboptimality
    # even when the input is far outside the comparison hull.
    grid = (F(-1), F(-1, 4), F(0), F(1, 3), F(1))
    eps = F(1, 4)
    for x, v in product(grid, (F(-10**50), F(-1, 2), F(2, 5), F(10**60))):
        project = min(1, max(-1, v))
        objective = lambda u: (u-v)**2/2
        oracle = lambda u: min(grid, key=lambda z: (u-v)*z)
        u = oracle(x)
        check(objective(u)-objective(project) <= 2, "first projection step")
        for _ in range(1+int(16/eps**2)):
            z = oracle(u)
            if (u-v)*(u-z) <= eps:
                break
            new = u+eps*(z-u)/4
            check(objective(u)-objective(new) >= eps**2/8, "gap descent")
            u = new
        check(max((u-v)*(u-z) for z in grid) <= eps, "variational gap")


def channel_and_packing():
    for i, j in product(range(33), repeat=2):
        t = F(i, 64)
        u = F(j, 32)
        w = u+t*u*(1-u)
        jac = 1+t*(1-2*u)
        deriv_u = -u*(1-u)/jac
        log_derivative = -(1-2*u-2*t*deriv_u)/jac
        check(0 <= w <= 1 and (1+t)**2-4*t*w == jac**2, "channel inverse")
        check(F(2, 3) <= 1/jac <= 2 and abs(deriv_u) <= F(1, 2), "density")
        check(abs(log_derivative) <= 3 and abs(log_derivative/jac) <= 6,
              "log derivative")
    check(36/F(2, 3) == 54 and 54*1024 == 864*64, "relative entropy factors")
    check((F(1, 2)-F(1, 3))/8 == F(1, 48), "mean shape multiplier")
    for d in range(2, 129):
        for s in (1, d):
            alpha = F(1, 4096*s*s)
            sep = alpha/(144*1024*s*s)
            check(30*alpha < F(1, 32*s*s) and 3+30*alpha < 32, "Hessian")
            check(F(1, 4*s)**2 * F(3, 4)/48 == F(1, 1024*s*s), "visit cost")
            check((8/sep)**4*sep**4 == 8**4, "small horizon")
            for root in (2, 4, 32):
                T = root**(d+6)
                rate = root**(d+4)
                rad = F(1, 32*s*root)
                count = (1/(16*s*rad))**d
                check(count*(2*rad)**d == F(1, 8*s)**d, "covering volume")
                check(F(1, 2*s)-F(1, 8*s)-rad >= F(1, 4*s), "costly supports")
                check(T*rad**6/count == F(16**d, 32**(d+6)*s**6), "packing balance")
                threshold = sep*rate/8
                check(threshold == alpha*T*rad**2/1152, "testing threshold")
                kl = 864*s*s*alpha**2*rad**4*threshold/count
                check(kl == F(864, 1152)*s*s*alpha**3*F(16**d, 32**(d+6)*s**6)
                      < F(1, 16), "information")
                check((T//2)*alpha*rad**2/48 >= sep*rate, "separation")

    # Test stationarity for nonzero coordinates in both blocks. Each
    # central difference is exact by the even bump and axis quadratics.
    for d in range(2, 8):
        s = d
        alpha = F(1, 4096*s*s)
        rad = F(1, 64*s)
        z = (F(1, 2*s),)+(F(1, 32*s),)*(d-1)
        for p in range(1, d):
            X = sum(v*v for v in z[:p])
            Y = sum(v*v for v in z[p:])
            grad = tuple(2*(1-Y/4)*v for v in z[:p])+tuple(-X*v/2 for v in z[p:])

            def shape(point, bump):
                dist = sum((x-y)**2 for x, y in zip(point, z))
                return (sum(x*x for x in point[:p])*(1-sum(y*y for y in point[p:])/4)
                        + bump*alpha*rad**2*pos(1-dist/rad**2)**3)

            for axis, bump in product(range(d), (0, 1)):
                lo = z[:axis]+(z[axis]-rad/2,)+z[axis+1:]
                hi = z[:axis]+(z[axis]+rad/2,)+z[axis+1:]
                check(shape(hi, bump)-shape(lo, bump) == rad*grad[axis],
                      "stationarity before suffix")
                for n, m in ((3, 3), (3, 4)):
                    def expected(u):
                        linear = sum(a*b for a, b in zip(grad, u))
                        return n*(F(1, 2)+shape(u, bump)/48)+m*(F(1, 2)-F(n, 48*m)*linear)
                    check(expected(hi) == expected(lo), "common saddle")
            check(shape(z, 1)-shape(z, 0) == alpha*rad**2, "center signal")


def decode_payments(predictions, zero, delta):
    """Choose the closer value, using bit zero at equality."""
    return tuple(int(p > v + delta/2) for p, v in zip(predictions, zero))


def select_suffix(decoded, truth):
    wrong = [i for i in range(len(truth)) if decoded[i] != truth[i]]
    return wrong[0] if wrong else 0


def check_selector(predictions, zero, delta, truth):
    # Reference rule uses distances and lexicographic tie-breaking. It
    # neither calls the midpoint rule nor uses its answer to find an error.
    oracle = tuple(min((abs(p-v), 0), (abs(p-(v+delta)), 1))[1]
                   for p, v in zip(predictions, zero))
    first = next((j for j, (a, b) in enumerate(zip(oracle, truth))
                  if a != b), None)
    required = 0 if first is None else first
    decoded = decode_payments(predictions, zero, delta)
    chosen = select_suffix(decoded, truth)
    check(len(oracle) == len(truth) and decoded == oracle, "nearest payment and tie")
    check(chosen == required, "first disagreement and default")
    if first is not None:
        check(decoded[chosen] != truth[chosen], "selected bit is wrong")
        gap = abs(predictions[required]-zero[required]-delta*truth[required])
        check(2*gap >= delta, "error pays half the separation")
    return required, first is not None


def selector_probes():
    delta = F(1, 32)
    zero = (F(0),)*3
    pred = (F(0), delta/2, delta)
    check(decode_payments(pred, zero, delta) == (0, 0, 1), "midpoint fixture")
    known = {(0, 1, 1): 1, (0, 0, 0): 2, (0, 1, 0): 1, (0, 0, 1): 0}
    for word in product((0, 1), repeat=3):
        index, error = check_selector(pred, zero, delta, word)
        if word in known:
            check(index == known[word], "known first error")
        check(error == (word != (0, 0, 1)), "successful decoding")
        for v in (F(0), F(11, 7)):
            eps = F(1, 2**80)
            mid = v+delta/2
            check_selector((mid-eps, mid, mid+eps), (v,)*3, delta, word)


def adaptive_suffix():
    selector_probes()
    # Verify the scaled rate balance without evaluating irrational powers.
    for d in range(2, 129):
        for s in (1, d):
            alpha = F(1, 4096*s*s)
            sep = alpha/(144*1024*s*s)
            check((8/sep)**4 >= 2**128, "large test threshold")
            coeff = F(864, 1152)*s*s*alpha**3*F(16**d, 32**(d+6)*s**6)
            check(16*coeff <= F(1, 1024), "log information coefficient")
            for log_t in (128, 201, 512):
                T = 2**log_t
                lam = lgceil(2*T)
                r_power = F(lam, T*(32*s)**(d+6))
                check(T*r_power*(16*s)**d == F(16**d*lam, 32**(d+6)*s**6),
                      "multi-bump balance")
                check(lam**4 <= T and lam <= 2*log_t, "small log")
                log_m_lower = (2+F(3*log_t, 16))*F(2, 3)
                check(log_m_lower >= 16 and lam <= 16*log_m_lower, "packing log")
    check(4*(F(1, 16)+F(1, 1024)) < F(1, 3), "Markov")
    check(F(2, 3)*(1-F(1, 4)) == F(1, 2), "whole-vector error")
    check(F(1, 2)*F(1, 2)-F(1, 8) == F(1, 8), "selected loss")
    check(all(lgceil(2*t) <= t for t in range(1, 2049)), "short horizons")

    # Obtain rational payments where BOTH continuous densities are rational.
    # Intersect the two positive Jacobian equations by a line through w=0.
    # One parameter pair per arm, with bumps of equal height.
    delta = F(1, 8*4096*64**2)
    pairs = [(F(i, 128), F(i, 128)+delta) for i in (3, 4, 6)]

    def observation(pair, interpolation):
        t0, t1 = pair
        ratio = t1/t0
        a, b = 1+t0, 1+t1
        slope = ratio*(a/b+interpolation*(1-a/b))
        change = 2*(ratio*a-b*slope)/(slope*slope-ratio)
        j0, j1 = a+change, b+change*slope
        w = (a*a-j0*j0)/(4*t0)
        check(0 < w < 1 and j0 > 0 and j1 > 0, "interior density sample")
        check(j1*j1 == b*b-4*t1*w, "second inverse Jacobian")
        return w, (1/j0, 1/j1)

    samples = [[observation(pair, q) for q in (F(1, 4), F(3, 4))]
               for pair in pairs]
    bits = list(product((0, 1), repeat=3))
    events = 0
    # The first tape coordinate affects the adaptive actions. The second
    # is latent and will influence the future payments. For each path,
    # Bayes' rule is evaluated at the sampled continuous density values.
    tapes = list(product((0, 1), repeat=2))
    for seed, digits in product((0, 1), product((0, 1), repeat=4)):
        history = []
        last = F(0)
        by_arm = [[F(1), F(1)] for _ in pairs]
        for t, digit in enumerate(digits):
            arm = (seed+t+int(last > F(1, 2))) % 3
            last, dens = samples[arm][digit]
            history.append((arm, last, dens))
            for k in (0, 1):
                by_arm[arm][k] *= dens[k]
        mass = {}
        for tape, omega in product(tapes, bits):
            likelihood = F(1)
            prev = F(0)
            for t, (arm, w, dens) in enumerate(history):
                prescribed = (tape[0]+t+int(prev > F(1, 2))) % 3
                likelihood *= int(arm == prescribed)*dens[omega[arm]]
                prev = w
            mass[tape, omega] = likelihood
        total = sum(mass.values())
        prefix_sum = sum(row[1] for row in history)
        pred = [prefix_sum+F(3, 2)+F(i-1, 4) for i in range(3)]
        zero = [F(7, 2)+F(i, 32) for i in range(3)]
        post = []
        for omega in bits:
            joint = sum(mass[tape, omega] for tape in tapes)
            independent = prod(v[b]/sum(v) for v, b in zip(by_arm, omega))
            check(joint/total == independent, "posterior product under adaptive sampling")
            post.append(joint/total)
            for tape in tapes:
                check(mass[tape, omega]/joint == F(int(seed == tape[0]), 2),
                      "conditional tape independence")
            required, error = check_selector(pred, zero, delta, omega)
            # Evaluate the conditional mean at the independently required
            # suffix. The latent second tape bit affects actual payments.
            actual = [prefix_sum+F(3, 2)+F(required-1, 4)+F(2*tape[1]-1, 8)
                      for tape in tapes]
            av = sum(x*mass[tape, omega] for tape, x in zip(tapes, actual))/joint
            value = zero[required]+delta*omega[required]
            check(av == pred[required], "selected conditional expectation")
            check(not error or abs(av-value) >= delta/2, "first wrong suffix")
            events += error
        check(max(post) == prod(max(v)/sum(v) for v in by_arm), "vector MAP")
    check(events == 32*7, "adaptive decision replay")


def private_play():
    for T in range(1, 24):
        n = T//2
        for role in (-1, 1):
            paid = sum(F(1+(-1)**i*(role*(-1)**i), 2)
                       for i in range(2*n))+F(T-2*n, 2)
            check(abs(paid-F(T, 2)) == n, "alternating best response")
    for T in range(1, 8):
        for slopes in product((F(-1, 2), F(-1, 4), F(0), F(1, 2)), repeat=T):
            gap = sum(map(abs, slopes))-abs(sum(slopes))
            check(0 <= gap <= T//2, "affine optimum gap")

    def action(tape, own, payments):
        # Each tape fixes private contingent behavior. The common feedback
        # and own actions both affect the next action.
        j = len(payments)
        if j == 0:
            return F(tape)
        if payments[-1] < F(1, 3):
            return -own[-1]
        if payments[-1] > F(2, 3):
            return F(tape, 2)
        return (own[-1]+(-1)**j*tape)/2

    def play(T, sign, row_tape, col_tape, virtual=None):
        rows, columns, simulated, pay = [], [], [], []
        for i in range(T):
            # Compute the virtual action using only the earlier payments.
            if virtual is not None and i < T//2:
                simulated.append(action(virtual, simulated, pay))
            x = action(row_tape, rows, pay)
            y = action(col_tape, columns, pay)
            rows.append(x)
            columns.append(y)
            if i < T//2:
                effective = y if virtual is None else simulated[-1]
                pay.append((1+x*effective)/2)
            else:
                pay.append((1-sign*x)/2)
        return rows, columns, simulated, pay

    changed = 0
    for T in range(2, 14):
        n, m = T//2, T-T//2
        for rt, ct, real in product((-1, 0, 1), repeat=3):
            gap_sum = 0
            ext_sum = 0
            histories = []
            for sign in (-1, 1):
                A = play(T, sign, rt, ct)
                B = play(T, sign, rt, real, virtual=ct)
                check(A[0] == B[0] and A[3] == B[3], "pathwise row coupling")
                check(A[1][:n] == B[2], "simulated column")
                changed += A[1] != B[1]
                histories.append(A[3][:n])
                S = sum(A[3])
                ysum = sum(B[2])
                # Exact extrema, since the maximum of the affine slices
                # has its only possible interior breakpoint at x=0.
                va = min(max((T+n*x*y-m*sign*x)*F(1, 2) for y in (-1, 1))
                         for x in (-1, 0, 1))
                vb = min((T+x*ysum-m*sign*x)*F(1, 2) for x in (-1, 1))
                check(va == F(T+n-m, 2) and vb == (T+sign*ysum-m)/2,
                      "realized benchmarks")
                check(va-vb == (n-sign*ysum)/2, "hidden prefix interaction")
                check(abs(S-va)+abs(S-vb) >= va-vb, "coupling inequality")
                gap_sum += va-vb
                ext_sum += abs(S-va)+(S-vb)
            check(histories[0] == histories[1], "unrevealed continuation")
            check(gap_sum == n and ext_sum >= n, "both signs tradeoff")
    check(changed > 0, "coupled histories allow different actual columns")


    # A balanced prefix attains the two-sign external-regret bound.
    for n in range(2, 33, 2):
        for j, sign in product(range(33), (-1, 1)):
            regret = F(n*j, 64)
            y = [(-1)**t for t in range(n)]
            x = [-(1-2*regret/n)*u for u in y]
            total = sum((1+a*b)/2 for a, b in zip(x, y)) + F(n, 2)
            fixed = min(F(2*n+u*(sum(y)-sign*n), 2) for u in (-1, 1))
            check(total-fixed == regret and abs(total-n) == F(n, 2)-regret,
                  "two-sign equality")


# Ball-specific comparisons and the common-saddle adaptation calculation.
def index_budget(multiplier, labels, dimension=0):
    """Find a finite integer T satisfying T >= multiplier*w(T)."""
    base = 64 * (dimension + 1) * labels
    horizon = max(2, ceil(multiplier))
    for _ in range(64):
        w = lgceil(ceil(base * (horizon + 1) ** 5))
        if horizon >= multiplier * w:
            return horizon, w
        horizon = ceil(2 * multiplier * w)
    raise AssertionError("horizon construction")


def exponents():
    for d in range(2, 257):
        u = F(1, d + 2)
        v = F(2, d + 6)
        rho = 1 - v
        check(1 - u - rho == F(d - 2, (d + 2) * (d + 6)), "gap")
        check((u == v) == (d == 2) and u <= v, "scalar only")
        check(rho >= F(3, 4) and rho < 1, "range")
        for p in range(1, d):
            q = d - p
            check(max(p, q) <= d - 1 and p + q - 2 == d - 2, "fibers")
        for slots, rate in ((d, F(1, d + 3)), (d - 1, u), (F(d, 2), v)):
            check(rate * (slots + 3) == 1, "bandwidth balance")
            check((1 + rate * (slots + 1)) / 2 == 1 - rate, "variance")
            check(rate * (slots + 1) <= 1 - rate, "range term")
        check(F(1, 2) + v <= rho, "projected score")
        check((1 - rho) * (d + 4) / 2 == rho, "adaptation exponent")
        check(rho - F(d + 4, d + 6) == 0, "KL balance")
        check(F(1, d + 6) * 2 == v, "bump height")
        check(1 - F(1, 3) == (1 + F(1, 3)) / 2, "promised scalar")
        check(F(4, d + 2) / 4 == u, "tree log balance")
        check(F(2*(d+2), d+6) * (3+F(d, 2)) == d+2, "section logs")


def tree_parameters():
    # Check the budget with the entire candidate forest, not just final leaves.
    for d in range(2, 25):
        for j in (3, 4, 8, 12, 23):
            h = F(1, 2**j)
            pairs = (3*d/h)**(d-2)
            roots = 4*j*j*pairs
            cap = ceil(8*roots*(1+4*j/h)+(3*d/h)**(d-1))
            labels = 64*j*j*pairs*4**j
            check(8*roots*sum(4**i for i in range(j+1)) <= labels, "labels")
            check(8*roots*(1+4*j*F(4, 6)/h) <= cap, "all child labels")
            check(2*(10+1)+1 <= 24 and 8-2 == 6, "split thresholds")
            check((2/h+1)*(2*d/h+1)**(d-1) <= (3*d/h)**d, "list")
            t, w = index_budget(32*cap/h**3, labels + 2*cap + 4)
            check(h*t >= 1 and t*h**3 >= 32*cap*w, "tree feasibility")
            check(t*h*h/(8*(cap/h)) >= w, "tree tail")
            rate = h*h/cap
            check(w/rate + rate*cap*(t+2*h*t)/(2*h) <= 2*h*t, "weights")
            check(2*t*(labels+2*cap+4)*(t+1)**2 <= 2**w, "tree union")
            check((h**-1 + 1)*h <= 2, "line count")


def midpoint(a, b):
    return (a+b)/2


def hinge(z):
    return max(F(0), z)


@lru_cache(None)
def square_field(i, x, y):
    # Both orientations have genuine moving kinks. Slopes are below one.
    ax = F((5*i+1) % 17, 17)
    ay = F((7*i+3) % 19, 19)
    return (F(1, 2) + (abs(x-ax)-abs(y-ay))/4
            + (x*x-y*y+x*y)/16)


def edges(x, y, s):
    return ((x, y), (x+s, y), (x, y+s), (x+s, y+s),
            (x+s/2, y), (x+s/2, y+s), (x, y+s/2), (x+s, y+s/2))


def defects(values):
    a, b, c, d, e, f, g, h = values
    return (midpoint(a, b)-e, midpoint(c, d)-f,
            g-midpoint(a, c), h-midpoint(b, d))


def bilinear(v, a, b):
    return (1-b)*((1-a)*v[0]+a*v[1])+b*((1-a)*v[2]+a*v[3])


def quad_geometry():
    # Enumerate the full grid, including shared edges with multiplicity.
    for depth in range(5):
        n = 2**depth
        side = F(1, n)
        for i in (0, 1, 4):
            total = 0
            for row, col in product(range(n), repeat=2):
                x, y = side*row, side*col
                v = [square_field(i, *pt) for pt in edges(x, y, side)]
                gaps = defects(v)
                check(min(gaps) >= 0 and min(v) >= 0 and max(v) <= 1, "signs")
                total += sum(gaps)
                for a, b in product((F(1, 5), F(2, 3)), repeat=2):
                    err = square_field(i, x+a*side, y+b*side)-bilinear(v, a, b)
                    check(abs(err) <= 2*max(gaps), "chord defect")
            check(total <= 4, "level charge")
    # Every dyadic strip has enough room at both endpoints.
    for j in range(3, 18):
        h = F(1, 2**j)
        for i in range(j):
            a, b = -1+2**i*h, -1+2**(i+1)*h
            check(b-a <= min(a+1, 1-b), "strip secants")
        check(b == 0, "strip coverage")


def lifetimes():
    # A deterministic exact lifetime replay. This tests the tree separately
    # from sampling, whose expectation and second moment are checked below.
    T = 96
    j = 10
    h = F(1, 2**j)
    root = (F(0), F(0), F(1))
    def start(i):
        return [i, [F(0)]*8, None]
    nodes = {root: start(1)}
    active = [root]
    split_times = []
    targets = [(F(1, 3), F(2, 3)), (F(1, 2), F(1, 2)), (F(1), F(0))]
    real = dict.fromkeys(targets, F(0))
    for t in range(1, T+1):
        new_active = []
        for key in active:
            x, y, s = key
            birth, acc, death = nodes[key]
            check(death is None and birth <= t, "active predictability")
            for index, point in enumerate(edges(*key)):
                acc[index] += square_field(t//32, *point)
            high = max(defects(acc))
            check(high <= 10*h*T+1, "last active round")
            if high > 8*h*T and s > h:
                check(high-2*h*T > 6*h*T, "split charge")
                split_times.append(t)
                nodes[key][2] = t
                for dx, dy in product((F(0), s/2), repeat=2):
                    child = (x+dx, y+dy, s/2)
                    nodes[child] = start(t+1)
                    new_active.append(child)
            else:
                new_active.append(key)
        active = new_active
        for point in targets:
            real[point] += square_field(t//32, *point)
            key = root
            predicted, count, bill = F(0), 0, F(0)
            while True:
                x, y, s = key
                birth, acc, death = nodes[key]
                check(birth == count+1, "no retroactive samples")
                count += (death or t)-birth+1
                a, b = (point[0]-x)/s, (point[1]-y)/s
                predicted += bilinear(acc, a, b)
                bill += 2*max(defects(acc))
                if death is None:
                    break
                key = (x+(a >= F(1, 2))*s/2, y+(b >= F(1, 2))*s/2, s/2)
            check(count == t and abs(predicted-real[point]) <= bill, "path sum")
            check(bill <= (j+1)*2*(10*h*T+1), "lifetime error")
    check(len(set(split_times)) >= 2 and len(nodes) == 1+4*len(split_times),
          "staggered lifetimes")
    square_field.cache_clear()


def det2(u, v):
    return u[0]*v[1]-u[1]*v[0]


def coordinates(basis, x):
    a, b = basis
    return (det2(x, b)/det2(a, b), det2(a, x)/det2(a, b))


def adaptive_boxes():
    # A narrow oblique crease with a long tangential direction.
    grid = [(F(i, 32), F(j, 32))
            for i, j in product(range(-32, 33), repeat=2)]
    retained = [x for x in grid if abs(2*x[0]+3*x[1]) <= F(1, 16)]
    basis = max(combinations(retained, 2), key=lambda b: abs(det2(*b)))
    check(abs(det2(*basis)) >= F(1, 32), "nonzero box")
    for x in retained:
        u = coordinates(basis, x)
        check(max(map(abs, u)) <= 1, "Cramer enclosure")
        check(tuple(sum(basis[i][j]*u[i] for i in range(2))
                    for j in range(2)) == x, "basis identity")
    # The replacement procedure does not use the exhaustive maximum.
    local = ((F(1, 32), F(0)), (F(-1, 32), F(1, 32)))
    check(all(x in retained for x in local), "lattice seed")
    moves = 0
    while True:
        trial = next((b for x in retained for b in
                      ((x, local[1]), (local[0], x))
                      if abs(det2(*b)) > 2*abs(det2(*local))), None)
        if trial is None:
            break
        moves += 1
        local = trial
    check(0 < moves <= 1+2*lgceil(64), "determinant doubling")
    for x in retained:
        check(max(map(abs, coordinates(local, x))) <= 2, "local enclosure")
    basis = local
    # Verify tensor weights preserve a nonzero bilinear interaction.
    def field(x, y):
        return (F(1, 2) + abs(2*x[0]+3*x[1])/32 - abs(y)/8
                + (x[0]-x[1])*y/32)
    for a, b, c in product((F(-1, 3), F(1, 2)), repeat=3):
        weights = []
        labels = []
        for signs in product((-1, 1), repeat=3):
            u = tuple(sum(signs[i]*basis[i][j] for i in range(2))/2
                      for j in range(2))
            v = F(signs[-1], 2)
            p = prod((1+sign*coord)/2 for sign, coord in zip(signs, (a, b, c)))
            weights.append(p)
            labels.append((u, v))
        target = tuple((a*basis[0][j]+b*basis[1][j])/2 for j in range(2))
        check(sum(weights) == 1 and min(weights) > 0, "product law")
        check(sum(p*u[0]*v for p, (u, v) in zip(weights, labels)) ==
              target[0]*c/2, "bilinear interaction")
        # An off-box label and one coincident point with separate credit.
        pay = [field(*z) for z in labels]+[field(*labels[0]), F(1)]
        for credit in (weights+[0, 0], [0]*8+[1, 0]):
            h = F(1, 16)
            n = len(pay)
            cond = sum(w*y for w, y in zip(credit, pay))
            guesses = [w*y*n/h for w, y in zip(credit, pay)]
            check(sum(guesses)*h/n == cond, "one-payment mean")
            check(sum(g*g for g in guesses)*h/n-cond*cond <= n/h,
                  "one-payment variance")
    # Tight example for the need for independent row and column barycenters.
    check(sum(F(x*x, 2) for x in (-1, 1)) == 1, "correlated bias")
    check(sum(F(x*y, 4) for x, y in product((-1, 1), repeat=2)) == 0,
          "tensor cancellation")


def folded_channel():
    alpha = F(1, 4096)
    check(30*alpha < F(1, 32) and 6*alpha < 1, "bump Hessian and gradient")
    check((3+30*alpha)/32 < 1 and (3+6*alpha)/32 < 1, "smooth channel")
    check(F(3, 48)*2 < F(1, 2) and F(1, 8)+F(1, 4) <= F(1, 2),
          "suffix and prefix ranges")
    check(F(1, 2)-F(1, 8)-F(1, 16) >= F(1, 4), "cost region")
    check(F(1, 4)**2*F(3, 4)/48 == F(1, 1024), "stop constant")
    check(54*1024//64 == 864 and 54*1024 % 64 == 0, "KL coefficient")
    check(6**2/F(2, 3) == 54 and F(1, 2)-F(1, 3) == F(1, 6),
          "uniform density integral")

    def channel(s, u):
        return u+s*u*(1-u)

    for s, u in product([F(i, 48) for i in range(25)],
                        [F(i, 32) for i in range(33)]):
        w = channel(s, u)
        jac = 1+s*(1-2*u)
        check(0 <= w <= 1 and jac**2 == (1+s)**2-4*s*w, "channel inverse")
        check(F(2, 3) <= 1/jac <= 2, "density endpoints")
        du = -u*(1-u)/jac
        logder = -(1-2*u-2*s*du)/jac
        check(abs(du) <= F(1, 2) and abs(logder) <= 3 and
              abs(logder/jac) <= 6, "KL derivative")
    d0 = alpha/(144*1024)
    t0 = (8/d0)**4
    check(t0*d0**4 == 8**4 and 2*d0/8+d0/4 < 3*d0/4, "testing slack")
    check(F(2*144, 1152) == F(1, 4), "variation TV threshold")
    for d in range(2, 65):
        for j in (1, 2, 5):
            # T is a perfect (D+6)th power. Compare exact packing ratios.
            root = 2**j
            t = root**(d+6)
            rad = F(1, 32*root)
            val = root**(d+4)
            pack = (1/(16*rad))**d
            check(pack*(2*rad)**d == F(1, 8)**d, "covering volume")
            check(t*rad**2 == F(val, 1024), "testing height")
            check(t*rad**6/pack == F(16**d, 32**(d+6)), "information balance")
            n = t//2
            delta = n*alpha*rad**2/48
            check(delta >= d0*val, "expected saddle separation")
            cost = d0*val/8
            info = 864*alpha**2*rad**4*cost/pack
            check(info == F(864, 1152)*alpha**3*16**d/32**(d+6) < F(1, 16),
                  "testing information")
            check((1+F(1, 4)+alpha*rad**2) < 2, "kinked base range")

    rad = F(1, 64)

    def shape(z, p, folded=False, center=None):
        X, Y = sum(x*x for x in z[:p]), sum(y*y for y in z[p:])
        value = X*(1-Y/4)
        if folded:
            value += hinge(-z[0])/4
        if center is not None:
            dist2 = sum((a-b)**2 for a, b in zip(z, center))
            value += alpha*rad**2*max(0, 1-dist2/rad**2)**3
        return value

    # The fold is active here, away from the packing. Check a realized
    # payment as well as the additional midpoint defect across the fold.
    z = (F(-1, 2), F(0))
    plain, folded = shape(z, 1), shape(z, 1, True)
    check(plain == F(1, 4) and folded == F(3, 8), "active fold height")
    check(channel(folded/8, F(1, 2))-channel(plain/8, F(1, 2)) == F(1, 256),
          "realized fold payment")

    def defect(step, folded):
        left, mid, right = (shape((x, F(0)), 1, folded)
                            for x in (-step, F(0), step))
        return midpoint(left, right)-mid

    for step in (rad, F(1, 4), F(1, 2)):
        check(defect(step, True)-defect(step, False) == step/8,
              "fold midpoint defect")

    def base_gradient(z, p):
        X, Y = sum(x*x for x in z[:p]), sum(y*y for y in z[p:])
        return (tuple(2*(1-Y/4)*x for x in z[:p])
                + tuple(-X*y/2 for y in z[p:]))

    def aggregate(point, value, grad, n, m):
        dot = sum(c*x for c, x in zip(grad, point))
        suffix = F(1, 2)-F(n, 48*m)*dot
        return n*(F(1, 2)+value/48)+m*suffix

    def stationarity(z, p):
        grad = base_gradient(z, p)
        check(len(grad) == len(z), "gradient dimension")
        # The prefix shape is quadratic along each axis plus an even bump
        # about z. Here the fold vanishes on the entire test segment.
        # Thus each central difference is the exact analytic derivative.
        for k, slope in enumerate(grad):
            left = z[:k]+(z[k]-rad/2,)+z[k+1:]
            right = z[:k]+(z[k]+rad/2,)+z[k+1:]
            for folded, center in product((False, True), (None, z)):
                lo = shape(left, p, folded, center)
                hi = shape(right, p, folded, center)
                check((hi-lo)/rad == slope, "analytic shape derivative")
                for n, m in ((5, 5), (5, 6)):
                    check(aggregate(left, lo, grad, n, m) ==
                          aggregate(right, hi, grad, n, m),
                          "expected aggregate stationarity")

    probe = (F(1, 2), F(1, 16))
    stationarity(probe, 1)
    check(base_gradient(probe, 1) == (F(1023, 1024), F(-1, 128)),
          "reference gradient")

    # Disjoint joint supports for every split of dimensions 2, 3 and 4.
    for d in (2, 3, 4):
        centers = list(product((-rad, rad), repeat=d))
        for u, v in combinations(centers, 2):
            check(sum((x-y)**2 for x, y in zip(u, v)) >= 4*rad**2,
                  "open supports disjoint")
        for p in range(1, d):
            for u in centers:
                check(sum(x*x for x in u) <= F(1, 8)**2, "joint ball")
                z = (F(1, 2)+u[0],)+u[1:]
                base = shape(z, p)
                check(shape(z, p, True) == base >= F(3, 64), "ridge stop")
                for folded in (False, True):
                    signal = shape(z, p, folded, z)-shape(z, p, folded)
                    check(signal/48 == alpha*rad**2/48,
                          "expected signal coefficient")
                stationarity(z, p)


def ridge_obstructions():
    # Dyadic midpoint defect of the folded crease at 1/3.
    for j in range(1, 24):
        s = F(1, 2**j)
        left = (F(1, 3)//s)*s
        f = lambda x: F(1, 2)+abs(x-F(1, 3))/4
        gap = midpoint(f(left), f(left+s))-f(left+s/2)
        check(gap == s/12, "folded ridge defect")
        for d in (2, 3, 5, 9):
            count = (2**j)**(d-1)
            check(count*gap == s**(2-d)/12, "ridge cell count")
            check((count**2 > (2**j)**d) == (d > 2), "slot obstruction")
        # Linear height would break the tangent-coordinate midpoint inequality.
        if j >= 14:
            alpha = F(1, 4096)
            check(alpha*s > s*s and alpha*s*s < s*s, "height obstruction")
    # Staggered lifetimes still split all crease cells by this depth.
    for m in range(10, 25):
        h, t = F(1, 2**m), 2**(3*m)
        rounds = sum(1+int(96*h*t*2**i) for i in range(m-9+1))
        check(rounds < t, "staggered ridge splits")
    # Changing a common hinge to an isolated positive alternative on a flat
    # face violates convexity of the tangential slice.
    f0 = lambda x, y: F(1, 2)+abs(x)/4
    check(midpoint(f0(F(0), -1), f0(F(0), 1)) < f0(F(0), 0)+F(1, 100),
          "affine tangent obstruction")


def adaptation_checks():
    for d in range(2, 65):
        for root in (8, 16, 32):
            alpha = F(1, 4096)
            t = root**(d+6)
            rad = F(1, 32*root)
            allowance = alpha*t*rad**2/1152
            delta = (t//2)*alpha*rad**2/48
            check(delta >= 8*allowance, "forced variation distance")
            visits_cost = F(9, 16)/(864*alpha**2*16**d*rad**(d+4))
            information = 864*alpha**2*rad**4*visits_cost*(16*rad)**d
            check(information == F(9, 16), "adaptation stop cost")
            check(rad**(-d-4) == 32**(d+4)*root**(d+4), "adaptation rate")


# Probe distributions, conditional laws and variation budgets.
def payoff(f, x, y):
    """Quadratic with Hessian diagonal (a,-b) and mixed derivative c."""
    a, b, c, u, v, w = f
    return (a * x * x - b * y * y) / 2 + c * x * y + u * x + v * y + w


def saddle(f):
    """Solve the two interval variational inequalities on [-1,1]^2 exactly."""
    a, b, c, u, v, _ = f
    for ix, iy in product((-1, 0, 1), repeat=2):
        x, y = F(ix), F(iy)
        if ix == iy == 0:
            det = a * b + c * c
            if not det:
                continue
            x, y = (-b * u - c * v) / det, (a * v - c * u) / det
        elif ix == 0:
            if not a:
                continue
            x = -(c * y + u) / a
        elif iy == 0:
            if not b:
                continue
            y = (c * x + v) / b
        if abs(x) > 1 or abs(y) > 1:
            continue
        gx, gy = a * x + c * y + u, -b * y + c * x + v
        if all(gx * (t - x) >= 0 and gy * (t - y) <= 0 for t in (-1, 1)):
            return x, y, payoff(f, x, y)
    raise AssertionError(("missing saddle", f))


def regularized(f, m, n, a, b):
    dx, dy, c, u, v, w = f
    return (dx + m, dy + n, c, u - m * a, v + n * b,
            w + (m * a * a - n * b * b) / 2)


def quadratic_checks():
    games = [tuple(F(t, 16) for t in row) for row in (
        (1, 4, 2, 1, -3, 0), (3, 2, -2, -2, 2, 1),
        (0, 0, 4, 0, 1, -4), (2, 0, -3, 2, -2, 5),
    )]
    points = (F(-1), F(-3, 8), F(1, 6), F(1))
    count = 0
    for f, g, delta in product(games, games, (F(1, 32), F(1, 8))):
        _, yf, vf = saddle(f)
        xg, _, vg = saddle(g)
        check(vf - vg <= payoff(f, (1-delta)*xg, yf)
                - payoff(g, xg, (1-delta)*yf), "ordered value witness")
        for x, y in product(points, repeat=2):
            xx, yy = (1 - delta) * x, (1 - delta) * y
            d = payoff(f, xx, y) - payoff(g, x, yy)
            wx = f[0] * xx + f[2] * y + f[3]
            wy = g[1] * yy - g[2] * x - g[4]
            for m, n in ((F(3, 16), F(5)), (F(2), F(1, 7))):
                for ex, ey in ((0, 0), (F(-1, 7), F(1, 9))):
                    a, b = xx + wx/m + ex, yy + wy/n + ey
                    ff = regularized(f, m, n, a, b)
                    gg = regularized(g, m, n, a, b)
                    lhs = saddle(ff)[2] - saddle(gg)[2]
                    rhs = (d + delta * (wx*x + wy*y)
                           - (m*(delta*x-ex)**2 + n*(delta*y-ey)**2) / 2)
                    split = (d + delta * (wx*x + wy*y)
                             - delta**2 * (m*x*x + n*y*y) - m*ex*ex - n*ey*ey)
                    direct = (d + wx*(a-xx) + wy*(b-yy)
                              - (wx*wx/m + wy*wy/n + m*(x-a)**2 + n*(y-b)**2)/2)
                    check(lhs >= rhs == direct >= split, ("regularized comparison", lhs, rhs, direct))
                    count += 1
    return count


def geometry_checks():
    # A very thin scalene triangle, with the map to simplex coordinates.
    vertices = ((F(0), F(0)), (F(1, 2), F(0)), (F(1, 7), F(1, 10**8)))
    for i in range(11):
        for j in range(11-i):
            lam = (F(i, 10), F(j, 10), F(10-i-j, 10))
            x, y = [sum(w*p[k] for w, p in zip(lam, vertices)) for k in range(2)]
            l2 = 10**8*y
            l1 = 2*(x-l2/7)
            u = tuple(3*w-1 for w in (1-l1-l2, l1, l2))
            check(sum(u) == 0 and min(u) >= -1 and
                    tuple((w+1)/3 for w in u) == lam, "affine simplex map")

    # A corner of the square [-1,1]^2 and two exact unit normals in its cone.
    def direction(t):
        return ((1-t*t)/(1+t*t), 2*t/(1+t*t))

    hits = 0
    for j in range(1, 19):
        level = 2**j
        for index in range(1, 8):
            u = direction(F(index, 8))
            n = direction(F(index, 8) + F(1, 16 * ceil(sqrt(level))))
            # d = xi - p at p=(1,1), d + u - n is the error at p+n.
            d = (-F(1, 4*level), -F(1, 2*level))
            e = tuple(x-y for x, y in zip(u, n))
            check(sum(x*x for x in n) == sum(x*x for x in u) == 1, "unit")
            check(-sum(x*y for x, y in zip(d, u)) <= F(4, level), "cap")
            check(sum((x+y)**2 for x, y in zip(d, e)) <= F(25, level),
                    "unscaled boundary net")
            check(sum(x*x for x in d+e) <= F(33, level), "two vector errors")
            check(abs(sum(x*y for x, y in zip(n, d))) <= F(21, level),
                    "normal error")
            hits += 1

    # Facet integral and near/far constants in the convex minimum lemma.
    for dim in (1, 2, 3, 12, 47, 128, 512):
        radius = 2*(dim+1)**2
        cutoff = 4*(dim+1)*radius
        for distance in (cutoff+1, 2*cutoff, 20*cutoff):
            ratio = (1 + F(2*radius, distance-radius))**dim - 1
            check((distance+radius)*ratio <= 8*dim*radius, "cone density")
        check((1-F(1, 2*dim))**dim >= F(1, 2), "contracted density")
        check(2*cutoff-16*(dim+1)*radius <= -1-cutoff, "near test")
        check(3*2*dim*64*dim*radius <= 1024*(dim+1)**3*radius, "cone test")
    return hits


def sublevel_checks():
    """Exact sublevel law for g(x)=|x|, H=1 on [-width,width].
    Its contracted component has unit density on [-1/2,1/2].
    """
    dim = 1
    radius = 2*(dim+1)**2
    b0 = 16*(dim+1)*radius
    c0 = 1024*(dim+1)**3*radius

    def absolute_integral(left, right, f_left, f_right):
        # Integrate the absolute value of the affine interpolant.
        if f_left*f_right >= 0:
            return (right-left)*(abs(f_left)+abs(f_right))/2
        return (right-left)*(f_left*f_left+f_right*f_right)/(2*abs(f_left-f_right))

    count = 0
    for width, tilt, shift in product((1, 4, 1024, 10**7),
                                      (F(-3), F(-1, 3), F(0), F(1, 3), F(2)),
                                      (F(-512), F(0), F(1, 4), F(1))):
        # Convex piecewise affine alternative. Its minimum is at an endpoint or 0.
        def h(x):
            return shift+tilt*x+abs(x)/F(8)

        def difference(x):
            return h(x)-abs(x)

        if min(map(h, (-width, 0, width))) > -b0:
            continue
        atoms = sum(abs(difference(x)) for x in (-1, 0, 1))/3
        cone = (abs(difference(-1))+abs(difference(1)))/2
        contracted = sum(absolute_integral(l, r, difference(l), difference(r))
                         for l, r in ((F(-1, 2), F(0)), (F(0), F(1, 2))))
        check((atoms+cone+contracted)/3 >= F(1, c0), "drop of a convex minimum")
        count += 1
    check(count > 20, "insufficient near/far examples")
    return count


def scale_checks():
    count = 0
    for exponent in range(3, 22):
        delta = F(1, 2**exponent)
        for j in range(exponent+4):
            level = 2**j
            for gap in (16*delta, min(2, 17*delta), F(2), max(16*delta, F(7, 11))):
                s = delta
                while 2*s*level <= gap:
                    s *= 2
                check(gap/2 <= s*level <= min(8, max(gap, delta*level)), "scale")
                bound = gap+delta*level/4-6*delta-delta*level/16-s*level/16
                check(bound >= gap/2+delta*level/8 >= s*level/16, "regularized gap")
                count += 1
    for dim in (2, 3, 4, 7, 19, 100, 1024):
        radius = 2*(dim+1)**2
        base = 10**9*radius**2
        power = F(dim+6, 2)
        check(power-1 == F(dim+4, 2) and dim/power < 2, "time exponent")
        check(32*160000**dim <= (10**9)**dim, "probe count prefactor")
        check(1/(1-2**(-dim/2)) <= 2 and 1/(1-2**(-0.5)) <= 4, "dyadic sums")
        for log_t in (0.0, 100.0, 1000.0, 100000.0, 1000000.0):
            # Work with logs to avoid ever materializing A^D or T.
            log_factor = log(100*dim*(1+log(base)+log_t))
            log_delta = (log_factor + dim*log(base) - log_t)/float(power)
            if log_delta <= -log(8):
                log_m_upper = log(2) + dim*(log(1+32*radius)-2*log_delta)
                check(log(log_m_upper) <= log_factor, "witness count")
                check(isclose(float(power)*log_delta + log_t,
                                log_factor + dim*log(base), abs_tol=1e-8), "budget")
            log_eta = -36*log(2)+(log1p(log_t)-log_t)/float(power)
            log_m_lower = dim*(-11*log(2)-log_eta/2)
            check(log_m_lower >= (1+log_t)/8, "adaptive packing log")
            check(1+64*exp(log_t+3*log_eta-log_m_lower) <= log_m_lower/8,
                    "posterior odds budget")
    return count


def feedback_checks():
    """Enumerate a history tree with latent state, past-dependent functions
    and a terminal index that depends on the actions. Test both filtrations.
    """
    def game(bit, hist):
        shift = sum(1-2*a for a, _ in hist)
        return (F(shift, 6), F(bit, 2) + F(shift, 6))

    def distribution(hist):
        p = F(1, 3) if (not hist or hist[-1][0]) else F(3, 5)
        return (p, 1-p)

    horizon = 3
    leaves = []
    for bit, actions in product((-1, 1), product((0, 1), repeat=horizon)):
        hist, prob = (), F(1, 2)
        for a in actions:
            prob *= distribution(hist)[a]
            hist += ((a, game(bit, hist)[a]),)
        index = int(bit == 1) ^ actions[0] ^ actions[-1]
        leaves.append((bit, hist, index, prob))
    check(sum(row[-1] for row in leaves) == 1, "history probability")
    lhs = actual = naive = F(0)
    for t in range(horizon):
        for hist in {row[1][:t] for row in leaves}:
            rows = [row for row in leaves if row[1][:t] == hist]
            mass = sum(r[-1] for r in rows)
            q = distribution(hist)

            def means(group):
                size = sum(r[-1] for r in group)
                return tuple(sum(r[-1]*game(r[0], hist)[a] for r in group)/size
                             for a in (0, 1))

            g = means(rows)
            for i in (0, 1):
                chosen = [r for r in rows if r[2] == i]
                h = means(chosen) if chosen else g
                a = max((0, 1), key=lambda j: abs(h[j]-g[j]))
                sign = (h[a] > g[a]) - (h[a] < g[a])
                b = 1/q[a]
                lhs += sum(r[-1] for r in chosen)*abs(h[a]-g[a])
                coarse = coarse_var = F(0)
                fine, fine_var, fine_p = (defaultdict(F) for _ in range(3))
                for bit, path, index, p in rows:
                    action, y = path[t]
                    z = sign*(y-g[a])/q[a] if action == a else F(0)
                    d = sign*(game(bit, hist)[a]-g[a])
                    coarse += p*z
                    coarse_var += p*z*z
                    fine[bit] += p*(d-z)
                    fine_var[bit] += p*(d-z)**2
                    fine_p[bit] += p
                    if index == i:
                        actual += p*d
                        naive += p*z
                check(coarse == 0 and coarse_var <= 4*b*mass, "observed filtration")
                for bit in fine:
                    check(fine[bit] == 0 and fine_var[bit] <= 4*b*fine_p[bit],
                            "enlarged filtration")
    check(lhs == actual > 0, ("conditional identity", lhs, actual))
    check(naive != lhs, "the terminal index must cause a real selection effect")
    return len(leaves)


def posterior_checks():
    # Independent but nonidentical posterior signs. Enumerate acceptance coins
    # analytically and verify the hidden sign is fair at the first success.
    probabilities = (F(1, 9), F(4, 5), F(1, 30), F(7, 12))
    masses = [[F(0), F(0)] for _ in probabilities]
    failure = F(0)
    for bits in product((0, 1), repeat=len(probabilities)):
        prob = prod(p if bit else 1-p for bit, p in zip(bits, probabilities))
        for i, (p, bit) in enumerate(zip(probabilities, bits)):
            accept = min(p, 1-p)/(p if bit else 1-p)
            masses[i][bit] += prob*accept
            prob *= 1-accept
        failure += prob
    check(all(a == b > 0 for a, b in masses), "conditional fairness")
    check(failure == prod(abs(1-2*p) for p in probabilities), "failure probability")
    check(failure + sum(a+b for a, b in masses) == 1, "selection mass")
    # Density of U + e(1-U^2) by solving for the derivative at the root.
    for e, other in product((F(-1, 4), F(-1, 16), F(0), F(1, 32), F(1, 4)), repeat=2):
        for j in range(-20, 21):
            y = F(j, 20)
            slope1 = sqrt(1+4*e*(e-y))
            slope2 = sqrt(1+4*other*(other-y))
            check(abs(slope2/slope1-1) <= 6*abs(e-other) + 1e-14, "density ratio")
    return len(masses)


def bump_checks():
    count = 0
    for alpha in (F(1), F(1, 25), F(1, 1024)):
        eta0 = F(1, 2**36)
        eta = alpha**4 * eta0
        a = 64*alpha/2**18
        check(30*eta/(4*a*a) < 2*(3*alpha/8)**2/32, "bump Hessian")
        for radius in (1, 18, 200):
            r2 = F(radius**2)
            for i, j in ((1, -1), (-1, 1), (0, 0)):
                x0, y0 = alpha/2+i*alpha/32, j*alpha/32
                gx = x0*(2*r2-y0*y0)/16
                gy = -x0*x0*y0/16
                xs, ys = x0+4*gx/r2, y0-4*gy/r2
                check(abs(xs) <= 1 and abs(ys) <= 1 and
                        (abs(xs)+abs(ys))/2 <= alpha, "block saddle path")

                def late(x, y):
                    return -gx*x-gy*y+r2*((x-x0)**2-(y-y0)**2)/8

                for theta, u in product((-1, 1), (F(-1), F(-1, 3), F(1, 5))):
                    def combined(x, y):
                        bump = max(0, 1-((x-x0)**2+(y-y0)**2)/a**2)**3
                        return (x*x*(2*r2-y*y)/32 + late(x, y)
                                + (u+eta*(1-u*u)*theta*bump)/4)
                    val = combined(x0, y0)
                    for x, y in ((-radius, radius), (0, 0), (radius, -radius),
                                 (x0+a/3, y0-a/3), (x0-a/2, y0+a/2)):
                        check(late(xs, y) <= late(xs, ys) <= late(x, ys), "stage saddle")
                        check(combined(x0, y) <= val <= combined(x, y0),
                                "aggregate saddle")
                        count += 1
    return count


def private_checks():
    # One round per block. The players reuse hidden bits after block one.
    # The simulator knows both past actions and resamples the unrevealed bit.
    count = 0
    for alpha in (F(1), F(1, 3), F(1, 53)):
        real = (F(1, 2), F(1, 2), F(1), -alpha/2, alpha/2, F(0))
        check(saddle(real) == (-alpha/5, 3*alpha/5, alpha**2/5), "coupled saddle")
        for a, b in ((1, 0), (0, 1), (0, 0)):
            f = (F(a, 2), F(b, 2), F(1), -a*alpha/2, b*alpha/2, F(0))
            check(saddle(f)[2] == 0, "uncoupled value")
        laws = [defaultdict(F), defaultdict(F)]
        signed = defaultdict(F)
        for sim, c in product((0, 1), repeat=2):
            for x, y, secret, other, fresh in product((-1, 1), repeat=5):
                past = x*y
                private_bit = fresh if sim else secret
                second_x = F(private_bit+past+x, 3)
                second = second_x**2/4-alpha*second_x/2
                last_y = (other+y+past+second)/4
                third = c*(-last_y**2/4+alpha*last_y/2)
                if c == 1:
                    laws[sim][(y, other, past, second, last_y)] += F(1, 32)
                benchmark = second if sim else c*alpha**2/5
                signed[sim, c] += (past+second+third-benchmark)/32
                count += 1
        check(laws[0] == laws[1], "private history indistinguishability")
        diff = signed[0, 1]-signed[0, 0]-signed[1, 1]+signed[1, 0]
        check(diff == -alpha**2/5 and max(map(abs, signed.values())) >= alpha**2/20,
                "four-policy lower bound")
    return count


def prefix_checks():
    # A scalar with density (1+v)/2 on [-1,1], total variation one.
    # For each output bin integrate the exact preimage of the fractional part.
    count = 0
    for scale in (1, 5, 37):
        for bins in (2, 9, 31):
            masses = []
            for i in range(bins):
                mass = F(0)
                for j in range(-scale, scale):
                    lo = F(j*bins+i, bins*scale)
                    hi = F(j*bins+i+1, bins*scale)
                    mass += (hi-lo)*(2+hi+lo)/4
                masses.append(mass)
                check(abs(mass*bins-1) <= F(1, scale), "prefix density")
                count += 1
            check(sum(masses) == 1, "prefix mass")
    return count


def path_checks():
    count = 0
    for t in (1, 2, 5, 37, 128, 9999):
        for r in (0.5, 0.01):
            for p in (0, 0.0001, 0.1, 1, 10, t):
                j = min(t, max(1, floor((p*sqrt(t)/r)**(2/3))))
                length = ceil(t/j)
                a = 1/(128*sqrt(length))
                check(2*r*a*(j-1) <= p+1e-15, "path budget")
                check(36*length*a*a/16 < 1/16 and length <= 2*t/j, "block test")
                target = min(t, sqrt(t)+t**(2/3)*(p/r)**(1/3))
                check(t*a/32 >= target/20000, "dynamic lower bound rounding")
                # In [0,1] units the manuscript uses the channel bound
                # 54*(a/2)^2 per observation and an excess of a/64.
                check(54*length*a*a/4 < 1/16, "normalized block test")
                check(t*a/64 >= target/40000, "normalized lower bound rounding")
                count += 1
    # A sequence approaching and leaving the boundary of a compact interval.
    def loss(z):
        return F(1) if abs(z) == 1 else abs(z-F(1, 4))/2

    path = [F(j, 256) for j in range(238, 257)] + [F(1), F(-1), F(-255, 256)]
    variation = sum(abs(u-v) for u, v in zip(path, path[1:]))
    for delta in (F(1, 8), F(1, 16), F(1, 64)):
        length = F(0)
        segments = 0
        for j, z in enumerate(path):
            if j:
                length += abs(z-path[j-1])
            if not j or length > delta/4:
                length = F(0)
                u = round(4*z/delta)*delta/4
                segments += 1
            representative = (1-delta)*u
            other = (representative-(1-delta)*z)/delta
            check(abs(other) <= 1 and loss(representative) <= loss(z)+2*delta,
                    "inward comparator approximation")
        check(segments <= 1+4*variation/delta, "segment count")
    return count


def payment_scale_checks():
    # The signed path experiment is mapped to [0,1] in the paper.
    # Compare the two realizations and the rescaled mean excess for each
    # sign and five actions, including both possible minimizers.
    a = F(1, 128*7)
    count = 0
    for sign, x in product((-1, 1), (-F(1), -a, F(0), a, F(1))):
        distance = abs(x-sign*a)
        theta = distance/4
        check(0 <= theta <= F(1, 2), "normalized channel parameter")
        for u in (F(0), F(1, 5), F(1, 2), F(8, 9), F(1)):
            v = 2*u-1
            raw = v + (1-v*v)*distance/8
            normalized = u + theta*u*(1-u)
            check((1+raw)/2 == normalized, "payment rescaling")
        check(theta/6 == distance/24, "normalized mean excess")
        opposite = abs(x+sign*a)/4
        check(54*49*(theta-opposite)**2 <= 54*49*a*a/4 < F(1, 16),
              "normalized block information")
        count += 1
    return count


def main():
    checks = (
        ("polynomial constants and inequalities, D=2..256", parameters),
        ("exact dyadic budgets, caps and confidence", budgets),
        ("sharper tilt and full dimension exponent", lambda: parameters(True)),
        ("dyadic budgets with the sharper tilt", lambda: budgets(True)),
        ("asymmetric gauge, fixed contraction and kernel moments", radial_and_kernel),
        ("clipped potential, volume weights and cap examples", potential),
        ("Gibbs cancellation and centered entropy bound", tilt_cancellation),
        ("simplex, unequal label sampling and projection", weighted_measurements),
        ("last reset interval", last_mode),
        ("smooth channel, scaled packing and stationarity", channel_and_packing),
        ("adaptive suffix, posterior bits and conditional tape", adaptive_suffix),
        ("alternation, external regret and private-tape coupling", private_play),
        ("quadtree budgets", tree_parameters),
        ("exponent comparisons", exponents),
        ("quadtree chord defects", quad_geometry),
        ("staggered lifetime replay", lifetimes),
        ("oblique boxes and one-read moments", adaptive_boxes),
        ("folded channel and centered differences", folded_channel),
        ("isotropic ridge counts", ridge_obstructions),
        ("common-saddle adaptation", adaptation_checks),
    )
    for title, test in checks:
        test()
        print("PASS", title)
    counted = (
        ("quadratic comparisons", quadratic_checks),
        ("corner and simplex geometry", geometry_checks),
        ("convex sublevel laws", sublevel_checks),
        ("scale and dimension bounds", scale_checks),
        ("adaptive feedback histories", feedback_checks),
        ("posterior selection and densities", posterior_checks),
        ("perturbed saddle inequalities", bump_checks),
        ("private player histories", private_checks),
        ("oblivious prefix extraction", prefix_checks),
        ("variation budgets", path_checks),
    )
    expected = (2048, 126, 38, 1216, 16, 4, 810, 384, 126, 72)
    check(len(counted) == len(expected), "suite size")
    subtotal = 0
    for (label, test), size in zip(counted, expected):
        cases = test()
        check(cases == size, (label, cases, size))
        subtotal += cases
        print("PASS", label, "("+str(cases)+")")
    normalized = payment_scale_checks()
    check(subtotal == 4840 and normalized == 10 and subtotal+normalized == 4850,
          "probe and path case count")
    print("PASS probe and path suite (4840 cases + 10 payment rescalings = 4850)")
    print("All finite checks passed.")


if __name__ == "__main__":
    main()
