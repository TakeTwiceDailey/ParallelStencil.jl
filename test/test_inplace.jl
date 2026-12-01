using Test
using ParallelStencil
import ParallelStencil: inplace_buffer_index, inplace_buffer_length, inplace_nb_edgepoints, inplace_edge_point, inplace_commit_entry!, inplace_commit_parts, inplace_commit_count, inplace_commit_li, inplace_slab, inplace_index_context, inplace_buffer_index_tz, define_inplace_meta

# Unit tests of the backend-independent logic of in-place updates (keyword argument `inplace`; see src/inplace.jl): the side buffer indexing
# and the deferral of the writes at the thread block edges. The latter is verified by simulating the memory-optimized execution on the CPU
# with an adversarial (random) execution order of the thread blocks (bricks): every brick reads all values it needs before writing (as the
# on-chip caching guarantees within a thread block), and the bricks are executed one after the other, such that any value read by a brick
# that was overwritten by another brick before would be detected. As in the kernel, every brick first saves the old values of its edge
# points (within the array) to the side buffer, then writes; the commit iterates over the edge points of each brick (inplace_commit_entry!).
# With z-slabs, the slabs are executed one after the other with alternating side buffers (refilled with NaN before reuse), and the commits
# follow the protocol of the launch (see parallel_call_memopt_inplace): after the kernel of a slab, the top z-edge planes of the previous
# slab and then everything but the top z-edge planes of the slab (everything for the last slab).

# Deterministic pseudo-random data and permutations (avoids a dependency on Random).
pseudo_rand(dims, seed) = reshape([(hash((i, seed)) % 1_000_003) / 1_000_003 for i in 1:prod(dims)], dims)
pseudo_shuffle(v, seed) = sort(v; by = x -> hash((x, seed)))

# Edge widths as computed for the kernel metadata, from the read offsets (`reads`) and the write location `w`.
function edges_of(reads, w)
    omin = Tuple(minimum(o[d] for o in (reads..., w)) for d in 1:3)
    omax = Tuple(maximum(o[d] for o in (reads..., w)) for d in 1:3)
    meta = define_inplace_meta((:T,), Dict{Any,Any}(:T => w), Dict{Any,Any}(:T => omin), Dict{Any,Any}(:T => omax), Dict{Any,Any}(:T => (1, :none)))
    return meta.edges[1]
end

function check_bijection(bx, by, bz, nbx, nby, nbz, e)
    n = inplace_buffer_length(bx, by, bz, nbx, nby, nbz, e)
    seen = falses(n)
    nb_edge = 0
    for blkz=1:nbz, blky=1:nby, blkx=1:nbx, tz=1:bz, ty=1:by, tx=1:bx
        j = inplace_buffer_index(tx, ty, tz, bx, by, bz, blkx, blky, blkz, nbx, nby, e)
        if j != 0
            (1 <= j <= n) || return false
            seen[j] && return false
            seen[j] = true
            nb_edge += 1
        end
    end
    return all(seen) && (nb_edge == n)
end

# The in-kernel evaluation of the buffer index (index context per thread + per z-plane part) must equal inplace_buffer_index.
function check_index_context(bx, by, bz, nbx, nby, nbz, e)
    for blkz=1:nbz, blky=1:nby, blkx=1:nbx, ty=1:by, tx=1:bx
        ctx = inplace_index_context(Int32(tx), Int32(ty), Int32(bx), Int32(by), Int32(blkx), Int32(blky), Int32(blkz), Int32(nbx), Int32(nby), Val(bz), Val(e))
        for tz=1:bz
            (inplace_buffer_index_tz(ctx, tz, Val(bz), Val(e)) == inplace_buffer_index(tx, ty, tz, bx, by, bz, blkx, blky, blkz, nbx, nby, e)) || return false
        end
    end
    return true
end

# inplace_edge_point must enumerate the edge points of a brick in the order of the brick-local part of inplace_buffer_index.
function check_edge_point_inverse(bx, by, bz, e)
    for li in 1:inplace_nb_edgepoints(bx, by, bz, e)
        tx, ty, tz = inplace_edge_point(li, bx, by, bz, e)
        ((1 <= tx <= bx) && (1 <= ty <= by) && (1 <= tz <= bz)) || return false
        (inplace_buffer_index(tx, ty, tz, bx, by, bz, 1, 1, 1, 1, 1, e) == li) || return false
    end
    return true
end

# Simulation of an in-place kernel `T[P+w] = Σ_o c_o*T[P+o]`, written only where all reads are in bounds (the other points are not written, as e.g. for boundary conditions).
# `slab_bricks=0`: no slabs; `retain_top=false`: negative control for slabs (the top z-edge planes of a slab are committed right away).
function simulate_inplace(T0, reads, w, ranges, bdims, layout; seed=1, slab_bricks=0, retain_top=true)
    bx, by, bz = bdims
    e     = edges_of(reads, w)
    coefs = [1.0 + 0.1k for k in 1:length(reads)]
    inbounds(A, p) = all(1 .<= p .<= size(A))
    newvalue(A, P) = all(inbounds(A, P .+ o) for o in reads) ? sum(c*A[(P .+ o)...] for (c, o) in zip(coefs, reads)) : nothing
    # Reference: two arrays.
    Tref = copy(T0)
    for iz in ranges[3], iy in ranges[2], ix in ranges[1]
        v = newvalue(T0, (ix, iy, iz))
        if !isnothing(v) Tref[((ix, iy, iz) .+ w)...] = v end
    end
    # In place, with deferral of the writes at the brick edges.
    T = copy(T0)
    nbx, nby, nbz = cld(length(ranges[1]), bx), cld(length(ranges[2]), by), cld(length(ranges[3]), bz)
    sb     = ((slab_bricks > 0) && (layout === :compact) && (e[5] + e[6] <= bz)) ? min(slab_bricks, nbz) : nbz
    nslabs = cld(nbz, sb)
    bufs   = (layout === :compact) ? [fill(NaN, inplace_buffer_length(bx, by, bz, nbx, nby, sb, e)) for _ in 1:2] : [fill(NaN, size(T)) for _ in 1:2]
    function commit!(buf, rs, nbs, part)
        for (skip, cnt, l1, l2, s1, s2) in inplace_commit_parts(part, bdims, e, nbs[3]), blkz in skip+1:skip+cnt, blky in 1:nbs[2], blkx in 1:nbs[1]
            apply_skip = (blkz == skip + cnt)
            for idx in 0:inplace_commit_count(l1, l2, s1, s2, apply_skip)-1
                inplace_commit_entry!(T, buf, rs, w, e, bdims, (nbs[1], nbs[2]), Val(layout), inplace_commit_li(idx, l1, s1, s2, apply_skip), blkx, blky, blkz)
            end
        end
    end
    rs_prev, nbs_prev = nothing, nothing
    for s in 1:nslabs
        rs, nbs = inplace_slab(ranges, (nbx, nby, nbz), s, sb, bz)
        buf, buf_prev = bufs[isodd(s) ? 1 : 2], bufs[isodd(s) ? 2 : 1]
        fill!(buf, NaN)
        lengths = length.(rs)
        for (blkx, blky, blkz) in pseudo_shuffle(vec([(i, j, k) for i in 1:nbs[1], j in 1:nbs[2], k in 1:nbs[3]]), seed + s)
            writes = []
            for tz in 1:bz, ty in 1:by, tx in 1:bx                                                         # all reads of the brick happen before its writes
                gx, gy, gz = (blkx-1)*bx + tx, (blky-1)*by + ty, (blkz-1)*bz + tz
                if (gx > lengths[1]) || (gy > lengths[2]) || (gz > lengths[3]) continue end
                P = (rs[1][gx], rs[2][gy], rs[3][gz])
                j = inplace_buffer_index(tx, ty, tz, bx, by, bz, blkx, blky, blkz, nbs[1], nbs[2], e)
                if (j != 0) && inbounds(T, P .+ w)                                                         # save of the old value of an edge point
                    if layout === :compact buf[j] = T[(P .+ w)...] else buf[(P .+ w)...] = T[(P .+ w)...] end
                end
                v = newvalue(T, P)
                if !isnothing(v) push!(writes, (P, v, j)) end
            end
            for (P, v, j) in writes
                if     j == 0                 T[(P .+ w)...] = v
                elseif layout === :compact   buf[j] = v
                else                          buf[(P .+ w)...] = v
                end
            end
        end
        if (s > 1) && retain_top commit!(buf_prev, rs_prev, nbs_prev, :top) end
        commit!(buf, rs, nbs, ((s < nslabs) && retain_top) ? :keep_top : :all)
        rs_prev, nbs_prev = rs, nbs
    end
    return T, Tref
end

# Same, but without deferral (negative control): must fail for stencils that cross the brick edges.
function simulate_inplace_nodefer(T0, reads, w, ranges, bdims; seed=1)
    T, Tref = simulate_inplace(T0, reads, w, ranges, bdims, :compact; seed=seed) # NOTE: only used to obtain Tref.
    bx, by, bz = bdims
    coefs = [1.0 + 0.1k for k in 1:length(reads)]
    inbounds(A, p) = all(1 .<= p .<= size(A))
    newvalue(A, P) = all(inbounds(A, P .+ o) for o in reads) ? sum(c*A[(P .+ o)...] for (c, o) in zip(coefs, reads)) : nothing
    T = copy(T0)
    lengths = length.(ranges)
    nbx, nby, nbz = cld(lengths[1], bx), cld(lengths[2], by), cld(lengths[3], bz)
    for (blkx, blky, blkz) in pseudo_shuffle(vec([(i, j, k) for i in 1:nbx, j in 1:nby, k in 1:nbz]), seed)
        writes = []
        for tz in 1:bz, ty in 1:by, tx in 1:bx
            gx, gy, gz = (blkx-1)*bx + tx, (blky-1)*by + ty, (blkz-1)*bz + tz
            if (gx > lengths[1]) || (gy > lengths[2]) || (gz > lengths[3]) continue end
            P = (ranges[1][gx], ranges[2][gy], ranges[3][gz])
            v = newvalue(T, P)
            if !isnothing(v) push!(writes, (P, v)) end
        end
        for (P, v) in writes T[(P .+ w)...] = v end
    end
    return T, Tref
end

const STENCILS = [ # (name, read offsets, write location)
    ("7-point",                      [(0,0,0), (-1,0,0), (1,0,0), (0,-1,0), (0,1,0), (0,0,-1), (0,0,1)],     (0,0,0)),
    ("27-point",                     vec([(i,j,k) for i in -1:1, j in -1:1, k in -1:1]),                      (0,0,0)),
    ("@inn-style (write at +1)",     [(1,1,1), (0,1,1), (2,1,1), (1,0,1), (1,2,1), (1,1,0), (1,1,2)],         (1,1,1)),
    ("asymmetric x-z, y-shift",      vec([(i,2,k) for i in -4:-1, k in -2:3]),                                (0,0,0)),
    ("one-sided z (upwind)",         [(0,0,-1), (0,0,-2)],                                                     (0,0,0)),
    ("wide x only",                  [(-3,0,0), (0,0,0), (3,0,0)],                                             (0,0,0)),
    ("4th order 3-D cross",          vcat([(0,0,0)], [(s*k,0,0) for s in (-1,1) for k in 1:2], [(0,s*k,0) for s in (-1,1) for k in 1:2], [(0,0,s*k) for s in (-1,1) for k in 1:2]), (0,0,0)),
]

@testset "$(basename(@__FILE__))" verbose=true begin
    @testset "edge widths" begin
        @test edges_of(STENCILS[1][2], (0,0,0)) == (1,1,1,1,1,1)
        @test edges_of(STENCILS[3][2], (1,1,1)) == (1,1,1,1,1,1)
        @test edges_of([(0,0,-1), (0,0,-2)], (0,0,0)) == (0,0,0,0,0,2)   # only the upper z-edge (the next brick in z reads the 2 top planes)
        @test edges_of([(-3,0,0), (0,0,0), (3,0,0)], (0,0,0)) == (3,3,0,0,0,0)
    end
    @testset "compact buffer index is a bijection onto 1:length" begin
        for e in ((1,1,1,1,1,1), (0,2,1,0,3,0), (4,0,0,0,2,3), (40,0,0,0,0,0), (5,5,5,5,5,5), (0,0,0,0,0,0)), (bx, by, bz) in ((8,4,5), (4,4,3), (3,2,2), (1,1,1))
            @test check_bijection(bx, by, bz, 3, 2, 2, e)
        end
    end
    @testset "in-kernel buffer index (index context) equals the buffer index" begin
        for e in ((1,1,1,1,1,1), (0,2,1,0,3,0), (4,0,0,0,2,3), (40,0,0,0,0,0), (5,5,5,5,5,5), (0,0,0,0,0,0)), (bx, by, bz) in ((8,4,5), (4,4,3), (3,2,2), (1,1,1), (32,4,32))
            @test check_index_context(bx, by, bz, 3, 2, 2, e)
        end
    end
    @testset "edge point enumeration is the inverse of the buffer index" begin
        for e in ((1,1,1,1,1,1), (0,2,1,0,3,0), (4,0,0,0,2,3), (40,0,0,0,0,0), (5,5,5,5,5,5), (0,0,0,0,0,0)), (bx, by, bz) in ((8,4,5), (4,4,3), (3,2,2), (1,1,1), (32,4,32))
            @test check_edge_point_inverse(bx, by, bz, e)
        end
    end
    @testset "simulated in-place update equals two-array update ($name, layout=$layout)" for (name, reads, w) in STENCILS, layout in (:compact, :full)
        for (nx, ny, nz, bdims, ranges_shift) in ((16, 8, 21, (8, 4, 5), 0), (24, 12, 13, (4, 4, 3), 0), (16, 8, 10, (8, 4, 4), 1))
            T0 = pseudo_rand((nx, ny, nz), nx)
            ranges = (1+ranges_shift:nx-ranges_shift, 1+ranges_shift:ny-ranges_shift, 1:nz) # NOTE: x-y-range lengths that are not multiples of the thread block size are fine for the logic tested here.
            for seed in 1:3
                T, Tref = simulate_inplace(T0, reads, w, ranges, bdims, layout; seed=seed)
                @test T == Tref
            end
        end
    end
    @testset "simulated in-place update with z-slabs equals two-array update ($name)" for (name, reads, w) in STENCILS
        for (nx, ny, nz, bdims, ranges_shift) in ((16, 8, 21, (8, 4, 5), 0), (24, 12, 13, (4, 4, 3), 0), (16, 8, 26, (8, 4, 4), 1), (16, 8, 40, (4, 4, 6), 1)) # NOTE: (4, 4, 6): slabs are used for all stencils (zlo + zhi <= 6).
            T0 = pseudo_rand((nx, ny, nz), nx)
            ranges = (1+ranges_shift:nx-ranges_shift, 1+ranges_shift:ny-ranges_shift, 1+ranges_shift:nz-ranges_shift)
            for slab_bricks in (1, 2), seed in 1:2
                T, Tref = simulate_inplace(T0, reads, w, ranges, bdims, :compact; seed=seed, slab_bricks=slab_bricks)
                @test T == Tref
            end
        end
    end
    @testset "negative control: z-slabs without retention of the top z-edge planes detect the races ($name)" for (name, reads, w) in filter(st -> edges_of(st[2], st[3])[6] > 0, STENCILS)
        T0 = pseudo_rand((24, 12, 31), 1)
        detected = any(begin T, Tref = simulate_inplace(T0, reads, w, (1:24, 1:12, 1:31), (4, 4, 6), :compact; seed=seed, slab_bricks=1, retain_top=false); T != Tref end for seed in 1:3)
        @test detected
    end
    @testset "negative control: without deferral the simulation detects the races ($name)" for (name, reads, w) in STENCILS
        T0 = pseudo_rand((24, 12, 13), 1)
        detected = any(begin T, Tref = simulate_inplace_nodefer(T0, reads, w, (1:24, 1:12, 1:13), (4, 4, 3); seed=seed); T != Tref end for seed in 1:5)
        @test detected
    end
end
