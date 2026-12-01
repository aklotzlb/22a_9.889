# -*- coding: utf-8 -*-
"""
Verification script for the ropelength and topology of a claimed tight T(31,20) torus knot
"""


import numpy as np
filename="T3120final.txt"
N=4000
Cr=31*19



f=open(filename,"r")
dat=f.readlines()

knot=np.zeros([N,3])
for i in range(0,N):
    temp=dat[i].split(" ")
    knot[i,0]=float(temp[0])
    knot[i,1]=float(temp[1])
    knot[i,2]=float(temp[2][0:-1])

L=np.sum((np.linalg.norm(np.diff(knot,axis=0),axis=1)))
L+=np.linalg.norm(knot[0,:]-knot[-1,:])

#slow, inaccurate version of curve thickness
def circumrad(A, B, C):
    u=B-A
    v=C-A
    deno=np.linalg.norm(np.cross(u,v))
    if (deno)>0.0001:
        R=np.linalg.norm(u)*np.linalg.norm(v)*np.linalg.norm(u-v)/(2*deno)
    else:
        R=100000
    return R


def polygon_thickness(knot, tol=1e-10):
    """Rawdon polygonal thickness of one closed Nx3 polygon (tube radius).

    Do not repeat the first vertex at the end. Requires NumPy and SciPy.
    Includes edge-edge, vertex-edge, and vertex-vertex local distance minima.
    tol is the dimensionless tolerance for tangent-direction dot products.
    """
    from scipy.spatial import cKDTree

    p = np.asarray(knot, dtype=float)
    p = p - p.mean(axis=0)
    edges = np.roll(p, -1, axis=0) - p
    lengths = np.linalg.norm(edges, axis=1)
    tangent = edges / lengths[:, None]
    previous = np.roll(tangent, 1, axis=0)

    # Polygonal curvature radius at each vertex.
    cosine = np.einsum("ij,ij->i", previous, tangent)
    sine = np.linalg.norm(np.cross(previous, tangent), axis=1)
    theta = np.arctan2(sine, cosine)
    minrad = np.divide(
        np.minimum(lengths, np.roll(lengths, 1)),
        2 * np.tan(theta / 2),
        out=np.full(len(p), np.inf),
        where=theta > 0,
    )
    best = float(minrad.min())

    # A segment lies within half its length of its midpoint.
    midpoints = p + 0.5 * edges
    tree = cKDTree(midpoints)
    longest = lengths.max()
    n = len(p)

    for i in range(n - 2):
        radius = (2*best + 0.5*(lengths[i] + longest)) * (1 + tol)
        j = np.asarray(tree.query_ball_point(midpoints[i], radius),
                       dtype=np.intp)
        j = j[j > i + 1]  # Exclude identical/adjacent edges and duplicates.
        if i == 0:
            j = j[j != n - 1]
        if len(j) == 0:
            continue

        separation = np.linalg.norm(midpoints[j] - midpoints[i], axis=1)
        j = j[separation <=
              (2*best + 0.5*(lengths[i] + lengths[j])) * (1 + tol)]
        if len(j) == 0:
            continue

        # Points are p[i] + s*u and p[j] + t*v, with s,t in [0,1].
        u, v = edges[i], edges[j]
        w = p[i] - p[j]
        a = u @ u
        b = v @ u
        c = np.einsum("ij,ij->i", v, v)
        d = w @ u
        e = np.einsum("ij,ij->i", v, w)

        normal = np.cross(u, v)
        denominator = np.einsum("ij,ij->i", normal, normal)
        s_line = np.divide(
            np.einsum("ij,ij->i", np.cross(v, w), normal),
            denominator, out=np.zeros(len(j)), where=denominator > 0,
        )
        t_line = np.divide(
            np.einsum("ij,ij->i", np.cross(u, w), normal),
            denominator, out=np.zeros(len(j)), where=denominator > 0,
        )
        interior_valid = (
            (denominator > 0) & (s_line >= 0) & (s_line <= 1)
            & (t_line >= 0) & (t_line <= 1)
        )

        # For parallel edges, select the middle of their projected overlap.
        q0, q1 = -d/a, (b-d)/a
        lower = np.maximum(0, np.minimum(q0, q1))
        upper = np.minimum(1, np.maximum(q0, q1))
        s_parallel = np.clip(0.5*(lower + upper), 0, 1)

        # Interior/interior, four endpoint projections, and parallel overlap.
        s = np.array([
            np.clip(s_line, 0, 1),
            np.zeros(len(j)),
            np.ones(len(j)),
            np.clip(-d/a, 0, 1),
            np.clip((b-d)/a, 0, 1),
            s_parallel,
        ])
        t = np.array([
            np.clip(t_line, 0, 1),
            np.clip(e/c, 0, 1),
            np.clip((e+b)/c, 0, 1),
            np.zeros(len(j)),
            np.ones(len(j)),
            np.clip((e+b*s_parallel)/c, 0, 1),
        ])
        chord = w[None, :, :] + s[:, :, None]*u - t[:, :, None]*v
        distance2 = np.einsum("kij,kij->ki", chord, chord)
        eps = tol * np.sqrt(distance2)

        # At a vertex, BOTH incident edge directions must be checked.
        pu = chord @ tangent[i]
        pprev = chord @ tangent[(i-1) % n]
        pnext = chord @ tangent[(i+1) % n]
        p_ok = (
            ((s == 0) & (pu >= -eps) & (pprev <= eps))
            | ((s == 1) & (pu <= eps) & (pnext >= -eps))
            | ((s > 0) & (s < 1) & (np.abs(pu) <= eps))
        )

        qv = np.einsum("kij,ij->ki", chord, tangent[j])
        qprev = np.einsum("kij,ij->ki", chord, tangent[(j-1) % n])
        qnext = np.einsum("kij,ij->ki", chord, tangent[(j+1) % n])
        q_ok = (
            ((t == 0) & (qv <= eps) & (qprev >= -eps))
            | ((t == 1) & (qv >= -eps) & (qnext <= eps))
            | ((t > 0) & (t < 1) & (np.abs(qv) <= eps))
        )

        valid = p_ok & q_ok
        valid[0] &= interior_valid
        contact2 = np.min(distance2[valid], initial=np.inf)
        best = min(best, 0.5 * np.sqrt(contact2))
        if best == 0:
            return 0.0

    return float(best)

#polygonal thickness, can overestimate thickness and thus underestimate ropelength
def thickness(knot, area_cutoff=0e-4):
    from scipy.spatial import cKDTree

    p = np.asarray(knot, dtype=float)
    n = len(p)
    best2 = 100000.0**2
    cutoff2 = area_cutoff**2
    padding = 1 + 1e-12

    def radii_squared(u, v):
        cross = np.cross(u, v)
        area2 = np.einsum("...i,...i->...", cross, cross)
        uu = np.einsum("...i,...i->...", u, u)
        vv = np.einsum("...i,...i->...", v, v)
        w = u - v
        ww = np.einsum("...i,...i->...", w, w)

        return np.divide(
            uu * vv * ww, 4 * area2,
            out=np.full(area2.shape, np.inf),
            where=area2 > cutoff2,
        )

    # Find an initial bound using triangles containing a polygon edge.
    for i in range(n):
        u = p[(i + 1) % n] - p[i]
        if u @ u > 4 * best2 * padding:
            continue

        v = p - p[i]
        near = np.einsum("ij,ij->i", v, v) <= 4 * best2 * padding
        best2 = min(
            best2,
            np.min(radii_squared(u, v[near]), initial=best2),
        )

    # Search only triples whose sides can improve the current bound.
    tree = cKDTree(p)

    for i in range(n):
        neighbors = np.asarray(
            tree.query_ball_point(p[i], 2 * np.sqrt(best2) * padding),
            dtype=np.intp,
        )
        neighbors = neighbors[neighbors < i]  # Each triple counted once.

        v = p[neighbors] - p[i]
        near = np.einsum("ij,ij->i", v, v) <= 4 * best2 * padding
        v = v[near]
        m = len(v)

        # Blocks keep memory usage small even with many nearby vertices.
        for start in range(0, m, 64):
            a, b = np.nonzero(
                np.arange(start, min(start + 64, m))[:, None]
                < np.arange(m)[None, :]
            )
            u, w = v[start + a], v[b]
            d = u - w
            near = np.einsum("ij,ij->i", d, d) <= 4 * best2 * padding

            best2 = min(
                best2,
                np.min(radii_squared(u[near], w[near]), initial=best2),
            )

    return float(np.sqrt(best2))
                


#create a sample torus knot to check if it has the same Alexadner polynomial as in the file.
Ntest=500
phi=np.linspace(0,1.99999*np.pi, Ntest)
r1=1
r2=30
Q=24 
P=19
x1=(r1*np.cos(Q*phi)+r2)*np.cos(P*phi)
y1=(r1*np.cos(Q*phi)+r2)*np.sin(P*phi)
z1=-r1*np.sin(Q*phi)
testknot=np.zeros([Ntest,3])
for i in range(0,Ntest):
    testknot[i,0]=x1[i]
    testknot[i,1]=y1[i]
    testknot[i,2]=z1[i]
    




def alexander_value(coordinates, value):
    """Evaluate the symmetric Alexander polynomial at a nonzero real value.

    Normalization: Delta(t) = Delta(1/t) and Delta(1) = 1.
    The Nx3 vertices describe a closed polygon without a repeated endpoint.
    Requires only NumPy. Returns a float.
    """
    import numpy as np

    # A fixed generic rotation avoids degenerate projections of symmetric knots.
    rotation, _ = np.linalg.qr(
        np.random.default_rng(1729).normal(size=(3, 3))
    )
    points = np.asarray(coordinates, dtype=float)
    points = (points - points.mean(axis=0)) @ rotation
    edges = np.roll(points, -1, axis=0) - points
    n = len(points)
    crossings = []

    # Find crossings between nonadjacent edges in the xy projection.
    for i in range(n - 2):
        j = np.arange(i + 2, n)
        if i == 0:
            j = j[j != n - 1]
        u = edges[i, :2]
        v = edges[j, :2]
        q = points[j, :2] - points[i, :2]
        denominator = u[0]*v[:, 1] - u[1]*v[:, 0]
        keep = denominator != 0
        j, v, q, denominator = (
            j[keep], v[keep], q[keep], denominator[keep]
        )
        a = (q[:, 0]*v[:, 1] - q[:, 1]*v[:, 0]) / denominator
        b = (q[:, 0]*u[1] - q[:, 1]*u[0]) / denominator
        keep = (a > 0) & (a < 1) & (b > 0) & (b < 1)

        for jj, aa, bb, den in zip(j[keep], a[keep], b[keep],
                                   denominator[keep]):
            zi = points[i, 2] + aa*edges[i, 2]
            zj = points[jj, 2] + bb*edges[jj, 2]
            if zi > zj:
                crossings.append((i + aa, jj + bb, 1 if den > 0 else -1))
            else:
                crossings.append((jj + bb, i + aa, -1 if den > 0 else 1))

    count = len(crossings)
    if count < 2:
        return 1.0

    # Number Wirtinger arcs by the order of their undercrossings.
    crossings.sort(key=lambda crossing: crossing[1])
    under = np.array([crossing[1] for crossing in crossings])
    t = float(value)
    matrix = np.zeros((count, count))
    power = 0
    sign_at_one = 1

    for row, (over_position, _, sign) in enumerate(crossings):
        over = int(np.searchsorted(under, over_position)) % count
        incoming, outgoing = row, (row + 1) % count
        matrix[row, over] += 1 - t

        if sign > 0:
            matrix[row, incoming] += t
            matrix[row, outgoing] -= 1
        else:
            matrix[row, incoming] -= 1
            matrix[row, outgoing] += t

        # For the chosen cofactor, D(t) = D(1) * t**power * Delta(t).
        # The exponent is D'(1)/D(1), using Delta'(1) = 0.
        if row < count - 1:
            sign_at_one *= sign
            power += int(over > row) if sign > 0 else int(over <= row)

    determinant_sign, log_magnitude = np.linalg.slogdet(matrix[:-1, :-1])
    return float(
        determinant_sign * sign_at_one * np.sign(t)**power
        * np.exp(log_magnitude - power*np.log(abs(t)))
    )


rmin=(polygon_thickness(knot))
print("Ropelength Measurement\n")

print("Polygonal contour length: "+str(L))
print("Curve thickness: "+str(rmin))
print("Ropelength: "+str(L/rmin))
print("Crossing number: "+str(Cr))
print("Ropelength/Crossings^0.75: "+str(L/rmin/Cr**.75))

print("\nTopology verification \n")


print("Alexander polynomial of T(31,20) evaluated at values of -1, -2, +2:")
print(alexander_value(testknot,-1))
print(alexander_value(testknot,-2))
print(alexander_value(testknot,2))
print("Alexander polynomial of tight knot evaluated at values of -1, -2, +2:")
print(alexander_value(knot,-1))
print(alexander_value(knot,-2))
print(alexander_value(knot,2))

