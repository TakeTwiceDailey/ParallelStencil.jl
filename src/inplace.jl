## IN-PLACE UPDATES (keyword argument `inplace` of memory-optimized kernels)
#
# All reads of an in-place array are served from on-chip memory, which holds the values from before any write of the thread block. Points
# that are read by other thread blocks ("edge points") are written to a side buffer and committed to the array after the kernel. Before
# writing an edge point, the kernel saves its old value to the side buffer, such that points not written by the kernel stay unchanged.
# A thread block covers a brick of (bx, by, bz=loopsize) points; the edge widths e = (xlo, xhi, ylo, yhi, zlo, zhi) are determined at
# parse time. Per brick, the side buffer stores the z-edge planes, then the y-edge rows and the x-edge columns of the remaining points.
# The kernel is launched slab by slab in z (bottom-up, same stream), with two alternating slab buffers: the top z-edge planes of a slab
# are read by the next slab and are therefore committed only after it.

const INPLACE_BUFFER_CACHE = Dict{Any, Any}()
const INPLACE_BUFFER_LOCK  = ReentrantLock()

@inline function inplace_clamped_edges(bx::Int, by::Int, bz::Int, e::NTuple{6,Int})
    xlo = min(e[1], bx); xhi = min(e[2], bx - xlo)
    ylo = min(e[3], by); yhi = min(e[4], by - ylo)
    zlo = min(e[5], bz); zhi = min(e[6], bz - zlo)
    return xlo, xhi, ylo, yhi, zlo, zhi
end

@inline function inplace_nb_edgepoints(bx::Int, by::Int, bz::Int, e::NTuple{6,Int})
    xlo, xhi, ylo, yhi, zlo, zhi = inplace_clamped_edges(bx, by, bz, e)
    nxe, nye, nze = xlo + xhi, ylo + yhi, zlo + zhi
    return nze*bx*by + (bz - nze)*nye*bx + (bz - nze)*(by - nye)*nxe
end

inplace_buffer_length(bx::Integer, by::Integer, bz::Integer, nbx::Integer, nby::Integer, nbz::Integer, e::NTuple{6,Int}) = Int(nbx)*Int(nby)*Int(nbz)*inplace_nb_edgepoints(Int(bx), Int(by), Int(bz), e)

# Side buffer index (kernel): the per-thread part (index context) is computed before the z-loop, the per-plane part (inplace_buffer_index_tz) in the loop; 0 for points that are not edge points.
@inline function inplace_index_context(tx, ty, bx, by, blkx, blky, blkz, nbx, nby, ::Val{bz}, ::Val{e}) where {bz, e}
    tx, ty, bx, by = tx % Int32, ty % Int32, bx % Int32, by % Int32
    zlo  = Int32(min(e[5], bz)); zhi = Int32(min(e[6], bz - min(e[5], bz))); nze = zlo + zhi
    xlo  = min(Int32(e[1]), bx); xhi = min(Int32(e[2]), bx - xlo); nxe = xlo + xhi
    ylo  = min(Int32(e[3]), by); yhi = min(Int32(e[4]), by - ylo); nye = ylo + yhi
    bxby = bx*by
    a_z  = (ty - Int32(1))*bx + tx
    if (ty <= ylo) | (ty > by - yhi)
        ky    = (ty <= ylo) ? (ty - Int32(1)) : (ylo + ty - (by - yhi) - Int32(1))
        a_col = nze*bxby + ky*bx + tx
        s_col = nye*bx
    elseif (tx <= xlo) | (tx > bx - xhi)
        kx    = (tx <= xlo) ? (tx - Int32(1)) : (xlo + tx - (bx - xhi) - Int32(1))
        a_col = nze*bxby + (Int32(bz) - nze)*nye*bx + (ty - ylo - Int32(1))*nxe + kx + Int32(1)
        s_col = (by - nye)*nxe
    else
        a_col = Int32(0)
        s_col = Int32(0)
    end
    nbe  = nze*bxby + (Int32(bz) - nze)*nye*bx + (Int32(bz) - nze)*(by - nye)*nxe
    base = (((Int64(blkz) - 1)*Int64(nby) + (Int64(blky) - 1))*Int64(nbx) + (Int64(blkx) - 1))*Int64(nbe)
    return (base, a_z, a_col, s_col, bxby)
end

@inline function inplace_buffer_index_tz(ctx::Tuple{Int64,Int32,Int32,Int32,Int32}, tz, ::Val{bz}, ::Val{e}) where {bz, e}
    base, a_z, a_col, s_col, bxby = ctx
    tz  = tz % Int32
    zlo = Int32(min(e[5], bz)); zhi = Int32(min(e[6], bz - min(e[5], bz)))
    if     tz <= zlo                 return base + Int64((tz - Int32(1))*bxby + a_z)
    elseif tz > Int32(bz) - zhi      return base + Int64((zlo + tz - (Int32(bz) - zhi) - Int32(1))*bxby + a_z)
    elseif a_col != Int32(0)         return base + Int64(a_col + (tz - zlo - Int32(1))*s_col)
    else                             return Int64(0)
    end
end

# Position (tx, ty, tz) in its brick of the `li`-th edge point of a brick.
@inline function inplace_edge_point(li::Int, bx::Int, by::Int, bz::Int, e::NTuple{6,Int})
    xlo, xhi, ylo, yhi, zlo, zhi = inplace_clamped_edges(bx, by, bz, e)
    nxe, nye, nze = xlo + xhi, ylo + yhi, zlo + zhi
    r   = li - 1
    nzp = nze*bx*by
    if r < nzp
        kz, r2 = divrem(r, bx*by)
        ky, kx = divrem(r2, bx)
        return kx + 1, ky + 1, (kz < zlo) ? (kz + 1) : (bz - zhi + (kz - zlo) + 1)
    end
    r  -= nzp
    nyp = (bz - nze)*nye*bx
    if r < nyp
        q, kx  = divrem(r, bx)
        zi, ky = divrem(q, nye)
        return kx + 1, (ky < ylo) ? (ky + 1) : (by - yhi + (ky - ylo) + 1), zi + zlo + 1
    end
    r     -= nyp
    q, kx  = divrem(r, nxe)
    zi, yi = divrem(q, by - nye)
    return (kx < xlo) ? (kx + 1) : (bx - xhi + (kx - xlo) + 1), yi + ylo + 1, zi + zlo + 1
end

@inline function inplace_commit_entry!(A, buf, ranges, w::NTuple{3,Int}, e::NTuple{6,Int}, bdims::NTuple{3,Int}, nblocks_xy::NTuple{2,Int}, li::Int, blkx::Int, blky::Int, blkz::Int)
    bx, by, bz = bdims
    tx, ty, tz = inplace_edge_point(li, bx, by, bz, e)
    gx, gy, gz = (blkx - 1)*bx + tx, (blky - 1)*by + ty, (blkz - 1)*bz + tz
    if (gx <= length(ranges[1])) && (gy <= length(ranges[2])) && (gz <= length(ranges[3]))
        px, py, pz = ranges[1][gx] + w[1], ranges[2][gy] + w[2], ranges[3][gz] + w[3]
        if (1 <= px <= size(A, 1)) && (1 <= py <= size(A, 2)) && (1 <= pz <= size(A, 3))
            j = (((blkz - 1)*nblocks_xy[2] + (blky - 1))*nblocks_xy[1] + (blkx - 1))*inplace_nb_edgepoints(bx, by, bz, e) + li
            @inbounds A[px, py, pz] = buf[j]
        end
    end
    return nothing
end

# Edge points of a commit (bricks in z to skip, bricks in z, first and last edge point, first and last edge point to skip in the top bricks): `:all`, `:top` (the top z-edge planes of the top bricks) or `:keep_top` (all others).
function inplace_commit_part(part::Symbol, bdims::NTuple{3,Int}, e::NTuple{6,Int}, nbz::Int)
    bx, by, bz = bdims
    zlo, zhi = inplace_clamped_edges(bx, by, bz, e)[5:6]
    nbe = inplace_nb_edgepoints(bx, by, bz, e)
    if     part === :all      return (0, nbz, 1, nbe, 1, 0)
    elseif part === :top      return (nbz - 1, 1, zlo*bx*by + 1, (zlo + zhi)*bx*by, 1, 0)
    else                      return (0, nbz, 1, nbe, zlo*bx*by + 1, (zlo + zhi)*bx*by)
    end
end

@inline inplace_commit_count(li_first::Int, li_last::Int, skip_first::Int, skip_last::Int, apply_skip::Bool) = (li_last - li_first + 1) - (apply_skip ? max(skip_last - skip_first + 1, 0) : 0)

@inline function inplace_commit_li(idx::Int, li_first::Int, skip_first::Int, skip_last::Int, apply_skip::Bool)
    li = li_first + idx
    return (apply_skip && (li >= skip_first)) ? li + max(skip_last - skip_first + 1, 0) : li
end

inplace_commit_backend!(::Val{package}, args...) where {package} = @NotLoadedError("in-place updates (keyword argument `inplace`): the extension for the package $package is not loaded.")

function inplace_commit!(::Val{package}, arrays::Tuple, bufs::Tuple, ranges, ::Val{write_offsets}, ::Val{edges}, ::Val{loopsize}, nblocks, nthreads, stream, part::Symbol) where {package, write_offsets, edges, loopsize}
    bdims = (Int(nthreads[1]), Int(nthreads[2]), Int(loopsize))
    nbs   = (Int(nblocks[1]), Int(nblocks[2]), Int(nblocks[3]))
    for k in 1:length(arrays)
        blkz_skip, nbz_launch, li_first, li_last, skip_first, skip_last = inplace_commit_part(part, bdims, edges[k], nbs[3])
        if (nbz_launch > 0) && (li_first <= li_last)
            inplace_commit_backend!(Val(package), arrays[k], bufs[k], ranges, write_offsets[k], Val(edges[k]), Val(bdims), nbs, stream, blkz_skip, nbz_launch, li_first, li_last, skip_first, skip_last)
        end
    end
    return nothing
end

has_inplace(metadata::Module) = isdefined(metadata, :inplace_optvars) && !isempty(metadata.inplace_optvars)

inplace_arrays(::Val{argspecs}, args::Tuple) where {argspecs} = map(spec -> inplace_array(args, spec), argspecs)
@inline inplace_array(args::Tuple, spec::Tuple{Int,Symbol}) = (spec[2] === :none) ? args[spec[1]] : getproperty(args[spec[1]], spec[2])

function inplace_buffers(arrays::Tuple, ::Val{edges}, ::Val{loopsize}, nblocks, nthreads, stream, parity::Int) where {edges, loopsize}
    return ntuple(k -> inplace_buffer(arrays[k], (k, parity), edges[k], loopsize, nblocks, nthreads, stream), length(arrays))
end

function inplace_buffer(A, slot::Tuple{Int,Int}, e::NTuple{6,Int}, loopsize::Int, nblocks, nthreads, stream)
    if ndims(A) != 3 @ArgumentError("in-place updates (keyword argument `inplace`): in-place arrays must be three-dimensional (obtained an array with $(ndims(A)) dimensions).") end
    len = inplace_buffer_length(nthreads[1], nthreads[2], loopsize, nblocks[1], nblocks[2], nblocks[3], e)
    key = (typeof(A), len, slot, objectid(stream))
    lock(INPLACE_BUFFER_LOCK) do
        get!(() -> similar(A, eltype(A), len), INPLACE_BUFFER_CACHE, key)
    end
end

# Bricks in z per slab: enough to launch at least INPLACE_SLAB_MIN_BLOCKS thread blocks; a single slab if the stencil reaches beyond one brick in z.
function inplace_slab_bricks(::Val{edges}, ::Val{loopsize}, ranges, nblocks) where {edges, loopsize}
    nbz = cld(length(ranges[3]), loopsize)
    if any(e -> e[5] + e[6] > loopsize, edges) return nbz end
    return min(max(1, cld(INPLACE_SLAB_MIN_BLOCKS, Int(nblocks[1])*Int(nblocks[2]))), nbz)
end

inplace_nb_slabs(ranges, slab_bricks::Int, loopsize::Int) = cld(cld(length(ranges[3]), loopsize), slab_bricks)

function inplace_slab(ranges, nblocks, s::Int, slab_bricks::Int, loopsize::Int)
    first = (s - 1)*slab_bricks*loopsize + 1
    last  = min(s*slab_bricks*loopsize, length(ranges[3]))
    return (ranges[1], ranges[2], ranges[3][first:last]), (Int(nblocks[1]), Int(nblocks[2]), cld(last - first + 1, loopsize))
end

"""
    free_inplace_buffers!()

Release the side buffers cached for in-place updates (keyword argument `inplace` of memory-optimized kernels).
"""
function free_inplace_buffers!()
    lock(INPLACE_BUFFER_LOCK) do
        empty!(INPLACE_BUFFER_CACHE)
    end
    return nothing
end

function check_no_inplace_hide_communication(metadata::Module)
    if has_inplace(metadata) @IncoherentCallError("@hide_communication: kernels with in-place arrays (keyword argument `inplace`) cannot be used within @hide_communication.") end
    return nothing
end

function check_no_inplace_ad(metadata::Module)
    if has_inplace(metadata) @ArgumentError("automatic differentiation (∇) is not supported for kernels with in-place arrays (keyword argument `inplace`).") end
    return nothing
end
