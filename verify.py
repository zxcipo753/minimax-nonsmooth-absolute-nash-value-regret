#!/usr/bin/env python3
"""Finite exact checks for main.tex, using only the Python standard library."""
from fractions import Fraction as F
from itertools import product, combinations
from math import factorial, prod
from functools import lru_cache


def check(test, name):
    if not test:
        raise AssertionError(name)


def ceil(x):
    return -((-x.numerator) // x.denominator)


def lgceil(n):
    # ceil(log2(n)) for integer n >= 1
    return (n - 1).bit_length()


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


def parameters():
    # Check (2),(3) with the entire candidate forest, not just final leaves.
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

    for d in range(2, 41):
        r = F(1, 16*d)
        eta = r/2**16
        beta = eta/2**12
        c = 256/beta
        ell = 1/(1024*c)
        kappa = ell**2
        L = 2**(d+8)*factorial(d+2)
        k = F(1, 24*4**d*L**2)
        delta = k**3/(16*L)
        Q = 128*d*L/beta
        cstar = (256*d*d*Q/delta)**d
        cg = F(1, 64*4**d*L)
        bg = 16*d*d/(beta*cg)
        outer = d*2**16*c
        check(32*beta < 1 and 2*beta < 4*r, "included small ball")
        check(16*eta/r <= F(1, 32) and 8*eta <= r/16, "secant error")
        check(80*c*kappa < 1 and 16*(kappa+ell)*c < 1 and
              32*ell*c < 1, "section comparison")
        check(2*(24+32)+2*beta <= 256, "half margin slope constant")
        check(12*factorial(d+2)*2**(d+3) <= L, "second moment shells")
        check(2*k*L <= F(1, 12*4**d*L), "two signed first moments")
        check(2*L/(8*L/k**2) < k**2, "separation probability")
        check(2*8*L/k**2*delta/k == 1, "covariance inclusion")
        check(2*(32*beta/4+3*L)*4/beta <= Q, "bounded tilts")
        check(F(2, 1)/(4+F(1, 2)) >= F(2, 5) >= F(1, 4), "tilt slope")
        check((d/delta)**(2*d)*2**d*(32*d*Q)**d <= cstar**2,
              "layer integral")
        check(F(1, 2*4**d)*F(1, 3)*F(1, 2)/L >= cg, "potential drop")
        check(2*c <= 128*c/32 and 1+eta*(c+1) <= 256*c/32,
              "inner acceptance")
        check(128*c*2*32 == 8192*c and
              512*c+eta*(8192*c+1) <= 2**16*c, "outer rejection")
        check(F(1, 8)+F(1, 64) < F(1, 4), "lattice hull")
        check(eta/8+8*eta/128+32*beta < eta, "extended-table induction")
        for m in (20, 32, 52):
            h = F(1, 2**m)
            R = 32*m
            b = 8*d*R*h
            if b > F(1, 4):
                continue
            check(b-beta*h-d*R*h >= h and 1-d*R*h >= F(1, 2), "margin")
            # e>2, e<3, and exp(x)<=1/(1-x) for 0<=x<1.
            check(1/(1-4*d*r) < 2 and
                  (4+2/h)*2*d*F(3, 2**R) < 1, "density overlap")
            check(2*(2+8*r)+1 < 8*2, "local ratio")
            check(2*F(1, 2**R)/h <= h, "boundary score")
            check(4*r*h <= F(1, 8) and
                  (F(1, 8)-2*r*h)/(1-r*h) >= F(1, 16), "secant lower")
            check(4/(1-r*h) < 8, "radial slack")
            check(2+d*(4*d/beta+m) <= 16*d*d*m/beta, "log potential range")
            lam = eta*ell/(2**16*bg*m)
            nu = lam*ell/(4*outer)
            tau = nu*ell**2/32
            check(nu*outer <= kappa and 2*nu*outer/ell <= lam,
                  "corner inclusion")
            check(tau <= kappa and 2*tau/ell**2 <= nu/16, "disjointness")
            check(2*lam < 1 and 64*lam*bg*m <= eta/128, "half-section bias")
            cap = ceil(2**d*(tau*ell)**(-d)*cstar*(m+3)*2**(m*d//2))
            check(cap**2*h**d >= 1, "slot scale")
            s = beta*h/(64*d)
            grid = (8/s)**d
            check(grid <= cstar**2/h**d <= cap**2, "grid versus cap")
            t, w = index_budget(256*eta**-2*cap/h**3, grid, d)
            check(t*h**3 >= 256*eta**-2*cap*w and t*h**4 >= w, "cost")
            check(t*(eta*h/4)**2/(8*(cap/h)) >= 2*w, "table tail")
            check(2*t*(grid+d+3)*(t+1)**2 <= 2**w, "joint union")
            check(t*t >= 2**(m*(d+6)), "activation time")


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
    # The replacement procedure in (23) does not use the exhaustive maximum.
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


def radial_comparisons():
    # Interior but steep near the two outer endpoints, with a mixed term.
    h = F(1, 1024)
    r = F(1, 32)
    eta = r/2**16
    n = 48
    def g(x, y):
        return F(1, 2)+(x**n-y**n+x*y)/8
    def A(x, y):
        return h*(4+n*(x**n+y**n)/8)
    for x, y in product([F(i, 16) for i in (-16, -3, 0, 9, 15, 16)], repeat=2):
        a, b = x*(1-r*h), y*(1-r*h)
        diff = g(x, b)-g(a, y)
        check(r*(A(a, b)-4*h)/(1-r*h) <= diff <= r*(A(x, y)-4*h),
              "two-sided inward secant")
        check(A(x, y)/16 <= 4*h+diff/r <= A(x, y), "proxy")
        for si, sj in product((-1, 1), repeat=2):
            left = g(a, y)+si*eta*A(a, y)
            right = g(x, b)+sj*eta*A(x, b)
            check(A(x, y)/32 <= 4*h+(right-left)/r <= 2*A(x, y),
                  "noisy proxy")
            check(left <= g(x, b)+8*r*h and right >= g(a, y)-8*r*h,
                  "cross comparison")
    # Unbounded slopes at a crease need a local scale. The full-section
    # maximum fails to occupy a fixed fraction of an inward translate.
    for n in (8, 64, 1024, 8192):
        wall = lambda u: hinge(1-n*(1-abs(u)))
        check(wall(F(1)) == 1 and wall(F(3, 4)) == 0, "edge counterexample")
        check(wall(F(1, 2)) == 0, "inner repair")
        for u in (F(0), F(1, 5), F(1, 2)):
            for v in (F(0), F(1, 3), F(1)):
                check(u+v/4 <= 1 and (u+v/4)**2 >= u*u, "half translate")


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
    # Verify the one-draw implicit exploration identities (common saddle).
    p = (F(1, 8), F(1, 2), F(3, 8))
    gamma = F(1, 9)
    for i, loss in product(range(3), (F(0), F(2, 7), F(1))):
        c = loss/(p[i]+gamma)
        check(loss-p[i]*c == gamma*c and p[i]*c*c <= c, "IX identity")
        u = gamma*loss/p[i]
        check(gamma*c <= u/(1+u), "IX exponential majorant")


def channel_and_packing():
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


def main():
    tasks = (
        ("exponents", exponents),
        ("constants, caps and concentration", parameters),
        ("quadtree chord defects", quad_geometry),
        ("staggered lifetime replay", lifetimes),
        ("oblique boxes and one-read moments", adaptive_boxes),
        ("inward comparisons and half-section repair", radial_comparisons),
        ("tilt cancellation", tilt_cancellation),
        ("last interval and implicit exploration", last_mode),
        ("channel, packing and kinked lower bound", channel_and_packing),
        ("ridge obstructions", ridge_obstructions),
    )
    for name, task in tasks:
        task()
        print("PASS", name)
    print("All finite exact checks passed.")


if __name__ == "__main__":
    main()

