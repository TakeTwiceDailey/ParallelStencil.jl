using Test
using ParallelStencil
import ParallelStencil: inplace_buffer_length, inplace_nb_edgepoints, inplace_index_context, inplace_buffer_index_tz, inplace_edge_point, inplace_commit_entry!, inplace_commit_part, inplace_commit_count, inplace_commit_li, inplace_slab, define_inplace_meta

# Backend independent logic of in-place updates (see src/inplace.jl). The in-place execution is simulated on the CPU with the thread blocks
# (bricks) executed one after the other in random order, each reading all its values before writing; any read of a value overwritten by
# another brick is thus detected. Slabs are executed bottom-up, with the commits in the order of the launch.

pseudo_rand(dims, seed) = reshape([(hash((i, seed)) % 1_000_003) / 1_000_003 for i in 1:prod(dims)], dims)
pseudo_shuffle(v, seed) = sort(v; by = x -> hash((x, seed)))

function edges_of(reads, w)
    omin = Tuple(minimum(o[d] for o in (reads..., w)) for d in 1:3)
    omax = Tuple(maximum(o[d] for o in (reads..., w)) for d in 1:3)
    return define_inplace_meta((:T,), Dict{Any,Any}(:T => w), Dict{Any,Any}(:T => omin), Dict{Any,Any}(:T => omax), Dict{Any,Any}(:T => (1, :none))).edges[1]
end

function bufindex(tx, ty, tz, bdims, blk, nbxy, e)
    ctx = inplace_index_context(tx, ty, bdims[1], bdims[2], blk[1], blk[2], blk[3], nbxy[1], nbxy[2], Val(bdims[3]), Val(e))
    return inplace_buffer_index_tz(ctx, tz, Val(bdims[3]), Val(e))
end

function check_bijection(bdims, nbs, e)
    n = inplace_buffer_length(bdims..., nbs..., e)
    seen = falses(n)
    for blkz=1:nbs[3], blky=1:nbs[2], blkx=1:nbs[1], tz=1:bdims[3], ty=1:bdims[2], tx=1:bdims[1]
        j = bufindex(tx, ty, tz, bdims, (blkx, blky, blkz), nbs[1:2], e)
        if j != 0
            ((1 <= j <= n) && !seen[j]) || return false
            seen[j] = true
        end
    end
    return all(seen)
end

function check_edge_point_inverse(bdims, e)
    for li in 1:inplace_nb_edgepoints(bdims..., e)
        t = inplace_edge_point(li, bdims..., e)
        (all(1 .<= t .<= bdims) && bufindex(t..., bdims, (1, 1, 1), (1, 1), e) == li) || return false
    end
    return true
end

# In-place update `T[P+w] = Σ_o c_o*T[P+o]`, written only where all reads are in bounds. `defer=false` or `retain_top=false`: negative controls.
function simulate_inplace(T0, reads, w, ranges, bdims; seed=1, slab_bricks=0, defer=true, retain_top=true)
    bx, by, bz = bdims
    e     = edges_of(reads, w)
    coefs = [1.0 + 0.1k for k in 1:length(reads)]
    inbounds(A, p) = all(1 .<= p .<= size(A))
    newvalue(A, P) = all(inbounds(A, P .+ o) for o in reads) ? sum(c*A[(P .+ o)...] for (c, o) in zip(coefs, reads)) : nothing
    Tref = copy(T0)
    for iz in ranges[3], iy in ranges[2], ix in ranges[1]
        v = newvalue(T0, (ix, iy, iz))
        if !isnothing(v) Tref[((ix, iy, iz) .+ w)...] = v end
    end
    T = copy(T0)
    nbx, nby, nbz = cld.(length.(ranges), bdims)
    sb     = ((slab_bricks > 0) && (e[5] + e[6] <= bz)) ? min(slab_bricks, nbz) : nbz
    nslabs = cld(nbz, sb)
    bufs   = [fill(NaN, inplace_buffer_length(bx, by, bz, nbx, nby, sb, e)) for _ in 1:2]
    function commit!(buf, rs, nbs, part)
        skip, cnt, l1, l2, s1, s2 = inplace_commit_part(part, bdims, e, nbs[3])
        for blkz in skip+1:skip+cnt, blky in 1:nbs[2], blkx in 1:nbs[1], idx in 0:inplace_commit_count(l1, l2, s1, s2, blkz == skip+cnt)-1
            inplace_commit_entry!(T, buf, rs, w, e, bdims, (nbs[1], nbs[2]), inplace_commit_li(idx, l1, s1, s2, blkz == skip+cnt), blkx, blky, blkz)
        end
    end
    rs_prev, nbs_prev = nothing, nothing
    for s in 1:nslabs
        rs, nbs = inplace_slab(ranges, (nbx, nby, nbz), s, sb, bz)
        buf, buf_prev = bufs[isodd(s) ? 1 : 2], bufs[isodd(s) ? 2 : 1]
        fill!(buf, NaN)
        for (blkx, blky, blkz) in pseudo_shuffle(vec([(i, j, k) for i in 1:nbs[1], j in 1:nbs[2], k in 1:nbs[3]]), seed + s)
            writes = []
            for tz in 1:bz, ty in 1:by, tx in 1:bx
                g = ((blkx-1)*bx + tx, (blky-1)*by + ty, (blkz-1)*bz + tz)
                if any(g .> length.(rs)) continue end
                P = (rs[1][g[1]], rs[2][g[2]], rs[3][g[3]])
                j = defer ? bufindex(tx, ty, tz, bdims, (blkx, blky, blkz), nbs[1:2], e) : 0
                if (j != 0) && inbounds(T, P .+ w) buf[j] = T[(P .+ w)...] end
                v = newvalue(T, P)
                if !isnothing(v) push!(writes, (P, v, j)) end
            end
            for (P, v, j) in writes
                if j == 0 T[(P .+ w)...] = v else buf[j] = v end
            end
        end
        if (s > 1) && retain_top commit!(buf_prev, rs_prev, nbs_prev, :top) end
        commit!(buf, rs, nbs, ((s < nslabs) && retain_top) ? :keep_top : :all)
        rs_prev, nbs_prev = rs, nbs
    end
    return T, Tref
end

const STENCILS = [ # (name, read offsets, write location)
    ("7-point",                  [(0,0,0), (-1,0,0), (1,0,0), (0,-1,0), (0,1,0), (0,0,-1), (0,0,1)],     (0,0,0)),
    ("27-point",                 vec([(i,j,k) for i in -1:1, j in -1:1, k in -1:1]),                      (0,0,0)),
    ("@inn-style (write at +1)", [(1,1,1), (0,1,1), (2,1,1), (1,0,1), (1,2,1), (1,1,0), (1,1,2)],         (1,1,1)),
    ("asymmetric x-z, y-shift",  vec([(i,2,k) for i in -4:-1, k in -2:3]),                                (0,0,0)),
    ("one-sided z",              [(0,0,-1), (0,0,-2)],                                                     (0,0,0)),
    ("wide x only",              [(-3,0,0), (0,0,0), (3,0,0)],                                             (0,0,0)),
    ("4th order 3-D cross",      vcat([(0,0,0)], [(s*k,0,0) for s in (-1,1) for k in 1:2], [(0,s*k,0) for s in (-1,1) for k in 1:2], [(0,0,s*k) for s in (-1,1) for k in 1:2]), (0,0,0)),
]

@testset "$(basename(@__FILE__))" verbose=true begin
    @testset "edge widths" begin
        @test edges_of(STENCILS[1][2], (0,0,0)) == (1,1,1,1,1,1)
        @test edges_of(STENCILS[3][2], (1,1,1)) == (1,1,1,1,1,1)
        @test edges_of([(0,0,-1), (0,0,-2)], (0,0,0)) == (0,0,0,0,0,2)
        @test edges_of([(-3,0,0), (0,0,0), (3,0,0)], (0,0,0)) == (3,3,0,0,0,0)
    end
    @testset "side buffer index" begin
        for e in ((1,1,1,1,1,1), (0,2,1,0,3,0), (4,0,0,0,2,3), (40,0,0,0,0,0), (5,5,5,5,5,5), (0,0,0,0,0,0)), bdims in ((8,4,5), (4,4,3), (3,2,2), (1,1,1), (32,4,32))
            @test check_bijection(bdims, (3, 2, 2), e)
            @test check_edge_point_inverse(bdims, e)
        end
    end
    @testset "simulated in-place update equals two-array update ($name)" for (name, reads, w) in STENCILS
        for (nxyz, bdims, shift) in (((16, 8, 21), (8, 4, 5), 0), ((24, 12, 13), (4, 4, 3), 0), ((16, 8, 26), (8, 4, 4), 1), ((16, 8, 40), (4, 4, 6), 1))
            T0 = pseudo_rand(nxyz, nxyz[1])
            ranges = (1+shift:nxyz[1]-shift, 1+shift:nxyz[2]-shift, 1+shift:nxyz[3]-shift)
            for slab_bricks in (0, 1, 2), seed in 1:2
                T, Tref = simulate_inplace(T0, reads, w, ranges, bdims; seed=seed, slab_bricks=slab_bricks)
                @test T == Tref
            end
        end
    end
    @testset "negative controls ($name)" for (name, reads, w) in STENCILS
        T0 = pseudo_rand((24, 12, 31), 1)
        @test any(begin T, Tref = simulate_inplace(T0, reads, w, (1:24, 1:12, 1:31), (4, 4, 6); seed=seed, defer=false); T != Tref end for seed in 1:5)
        if edges_of(reads, w)[6] > 0
            @test any(begin T, Tref = simulate_inplace(T0, reads, w, (1:24, 1:12, 1:31), (4, 4, 6); seed=seed, slab_bricks=1, retain_top=false); T != Tref end for seed in 1:3)
        end
    end
end
