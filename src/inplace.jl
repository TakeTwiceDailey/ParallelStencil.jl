## RUNTIME SUPPORT FOR IN-PLACE UPDATES (keyword argument `inplace` of memory-optimized kernels)
#
# Overview: a memory-optimized kernel serves all reads of an in-place array from its register queues and shared memory, which hold the
# values from before any write within the thread block. Writes to points that are read by *another* thread block (points within the
# stencil reach of the block edges, called "edge points" here) must however not reach the array before the kernel has completed, as
# the thread blocks are not ordered. Therefore, the kernel writes the new values of the edge points to a side buffer, and a commit
# kernel copies them into the array after the kernel. As the kernel might not write all edge points (e.g. due to boundary conditions),
# the kernel first stores the old value of each edge point in the side buffer (served from on-chip memory, as the write location is
# among the cached offsets), before any write to it; the commit therefore never introduces values that were not written by the kernel.
# The commit kernel is launched with one thread block per brick and iterates only over the edge points of its brick.
#
# Z-slabs: to keep the side buffers small, the kernel is launched slab by slab in z-dimension (a slab is a layer of `slab_bricks` bricks
# in z), bottom-up, on the same stream. The side buffer of a slab is committed right after the kernel of the slab, except for the top
# z-edge planes of its top brick, which are read by the next slab (they are therefore part of the edge points); these are committed
# after the kernel of the next slab. Thus, the side buffers of two slabs are needed at a time (they alternate). The edge points of the
# bottom bricks of a slab are still deferred, which is not required but harmless. Slabs require the stencil reach in z to be within
# one brick (`zlo + zhi <= loopsize`) and the compact layout; otherwise, the kernel is launched at once (a single slab).
#
# Geometry: the memory-optimized kernel is launched with thread blocks of size (bx, by, 1) and loops over `loopsize` (= bz) points in
# z-dimension; a thread block covers therefore a brick of (bx, by, bz) points. The local position of a point within its brick is
# (tx, ty, tz), with 1 <= tx <= bx, etc. For an in-place array with read offsets in [o_min, o_max] (per dimension; including the
# write location w), a point written at local position t is read by another brick if t <= o_max - w (lower edge) or t > b - (w - o_min)
# (upper edge). The edge widths `e = (xlo, xhi, ylo, yhi, zlo, zhi)` are computed at parse time.
#
# Buffer layouts: `:compact` (default) stores only the edge points: per brick, the edge points are enumerated densely as the union of
# the z-edge planes (full bx*by planes), the y-edge rows of the z-interior and the x-edge columns of the y-z-interior. `:full` uses a
# buffer of the size of the array and is intended for debugging only (it doubles the memory requirement).

const INPLACE_BUFFER_CACHE = Dict{Any, Any}()
const INPLACE_BUFFER_LOCK  = ReentrantLock()

# Clamp the edge widths to the brick size such that the lower and upper edge regions are disjoint (the set of edge points is unchanged).
@inline function inplace_clamped_edges(bx::Int, by::Int, bz::Int, e::NTuple{6,Int})
    xlo = min(e[1], bx); xhi = min(e[2], bx - xlo)
    ylo = min(e[3], by); yhi = min(e[4], by - ylo)
    zlo = min(e[5], bz); zhi = min(e[6], bz - zlo)
    return xlo, xhi, ylo, yhi, zlo, zhi
end

# Number of edge points per brick.
@inline function inplace_nb_edgepoints(bx::Int, by::Int, bz::Int, e::NTuple{6,Int})
    xlo, xhi, ylo, yhi, zlo, zhi = inplace_clamped_edges(bx, by, bz, e)
    nxe, nye, nze = xlo + xhi, ylo + yhi, zlo + zhi
    return nze*bx*by + (bz - nze)*nye*bx + (bz - nze)*(by - nye)*nxe
end

inplace_buffer_length(bx::Integer, by::Integer, bz::Integer, nbx::Integer, nby::Integer, nbz::Integer, e::NTuple{6,Int}) = Int(nbx)*Int(nby)*Int(nbz)*inplace_nb_edgepoints(Int(bx), Int(by), Int(bz), e)

# Index of the point at local position (tx, ty, tz) of brick (blkx, blky, blkz) in the compact side buffer; 0 if it is not an edge point.
@inline function inplace_buffer_index(tx::Integer, ty::Integer, tz::Integer, bx::Integer, by::Integer, bz::Integer, blkx::Integer, blky::Integer, blkz::Integer, nbx::Integer, nby::Integer, e::NTuple{6,Int})
    tx, ty, tz, bx, by, bz = Int(tx), Int(ty), Int(tz), Int(bx), Int(by), Int(bz)
    xlo, xhi, ylo, yhi, zlo, zhi = inplace_clamped_edges(bx, by, bz, e)
    nxe, nye, nze = xlo + xhi, ylo + yhi, zlo + zhi
    is_zedge = (tz <= zlo) | (tz > bz - zhi)
    is_yedge = (ty <= ylo) | (ty > by - yhi)
    is_xedge = (tx <= xlo) | (tx > bx - xhi)
    if !(is_zedge | is_yedge | is_xedge) return 0 end
    if is_zedge
        kz = (tz <= zlo) ? (tz - 1) : (zlo + tz - (bz - zhi) - 1)
        local_index = kz*bx*by + (ty - 1)*bx + tx
    elseif is_yedge
        ky = (ty <= ylo) ? (ty - 1) : (ylo + ty - (by - yhi) - 1)
        zi = tz - zlo - 1
        local_index = nze*bx*by + (zi*nye + ky)*bx + tx
    else
        kx = (tx <= xlo) ? (tx - 1) : (xlo + tx - (bx - xhi) - 1)
        zi = tz - zlo - 1
        yi = ty - ylo - 1
        local_index = nze*bx*by + (bz - nze)*nye*bx + (zi*(by - nye) + yi)*nxe + kx + 1
    end
    brick_index = ((Int(blkz) - 1)*Int(nby) + (Int(blky) - 1))*Int(nbx) + (Int(blkx) - 1)
    return brick_index*inplace_nb_edgepoints(bx, by, bz, e) + local_index
end

# Fast evaluation of inplace_buffer_index in the kernel: the part that depends only on the thread and its brick (the "index context") is
# computed once before the z-loop, in 32-bit arithmetic except for the brick offset; per z-plane, only a few 32-bit operations remain.
# Context: (brick offset, z-plane local index without the plane part, column base index, column stride per z-plane, bx*by); the column base
# index is 0 for columns that are not x- or y-edges (it is >= 1 otherwise). `bz` and `e` are compile-time constants.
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

# Index of the point at brick-local z-position `tz` in the compact side buffer, given the index context of the thread; 0 if it is not an edge point (equal to inplace_buffer_index).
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

# Local position (tx, ty, tz) of the `li`-th edge point of a brick (inverse of the brick-local part of `inplace_buffer_index`).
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

# Commit of the `li`-th edge point of brick (blkx, blky, blkz) (called by the backend commit kernels; `e` and `bdims` should be compile-time constants for performance).
@inline function inplace_commit_entry!(A, buf, ranges, w::NTuple{3,Int}, e::NTuple{6,Int}, bdims::NTuple{3,Int}, nblocks_xy::NTuple{2,Int}, ::Val{layout}, li::Int, blkx::Int, blky::Int, blkz::Int) where {layout}
    bx, by, bz = bdims
    tx, ty, tz = inplace_edge_point(li, bx, by, bz, e)
    gx, gy, gz = (blkx - 1)*bx + tx, (blky - 1)*by + ty, (blkz - 1)*bz + tz
    if (gx <= length(ranges[1])) && (gy <= length(ranges[2])) && (gz <= length(ranges[3]))
        px, py, pz = ranges[1][gx] + w[1], ranges[2][gy] + w[2], ranges[3][gz] + w[3]
        if (1 <= px <= size(A, 1)) && (1 <= py <= size(A, 2)) && (1 <= pz <= size(A, 3))
            if layout === :compact
                j = ((blkz - 1)*nblocks_xy[2] + (blky - 1))*nblocks_xy[1]*inplace_nb_edgepoints(bx, by, bz, e) + (blkx - 1)*inplace_nb_edgepoints(bx, by, bz, e) + li
                @inbounds A[px, py, pz] = buf[j]
            else
                @inbounds A[px, py, pz] = buf[px, py, pz]
            end
        end
    end
    return nothing
end

# Launch of the commit kernel of a backend; implemented in the extensions.
inplace_commit_backend!(::Val{package}, args...) where {package} = @NotLoadedError("in-place updates (keyword argument `inplace`): the extension for the package $package is not loaded.")

has_inplace(metadata::Module) = isdefined(metadata, :inplace_deferred_optvars) && !isempty(metadata.inplace_deferred_optvars)

# Extract the in-place arrays from the kernel call arguments: argspec = (position, field) with field = :none for a kernel argument itself or the name of a field of it (e.g. `V.x`).
inplace_arrays(::Val{argspecs}, args::Tuple) where {argspecs} = map(spec -> inplace_array(args, spec), argspecs)
@inline inplace_array(args::Tuple, spec::Tuple{Int,Symbol}) = (spec[2] === :none) ? args[spec[1]] : getproperty(args[spec[1]], spec[2])

function inplace_buffers(arrays::Tuple, ::Val{layout}, ::Val{edges}, ::Val{loopsize}, nblocks, nthreads, stream, parity::Int=1) where {layout, edges, loopsize}
    return ntuple(k -> inplace_buffer(arrays[k], (k, parity), layout, edges[k], loopsize, nblocks, nthreads, stream), length(arrays))
end

function inplace_buffer(A, slot::Tuple{Int,Int}, layout::Symbol, e::NTuple{6,Int}, loopsize::Int, nblocks, nthreads, stream)
    if ndims(A) != 3 @ArgumentError("in-place updates (keyword argument `inplace`): in-place arrays must be three-dimensional (obtained an array with $(ndims(A)) dimensions).") end
    shape = (layout === :compact) ? (inplace_buffer_length(nthreads[1], nthreads[2], loopsize, nblocks[1], nblocks[2], nblocks[3], e),) : size(A)
    key   = (typeof(A), shape, slot, objectid(stream))
    lock(INPLACE_BUFFER_LOCK) do
        get!(() -> similar(A, eltype(A), shape), INPLACE_BUFFER_CACHE, key)
    end
end

# Number of bricks in z-dimension per slab (see "Z-slabs" above): enough bricks per slab to fill the device (INPLACE_SLAB_MIN_BLOCKS thread blocks), unless overridden (`slab_bricks_override > 0`).
function inplace_slab_bricks(::Val{edges}, ::Val{loopsize}, ::Val{layout}, ranges, nblocks, slab_bricks_override::Int) where {edges, loopsize, layout}
    nbz = cld(length(ranges[3]), loopsize)
    if (layout !== :compact) || any(e -> e[5] + e[6] > loopsize, edges) return nbz end
    sb = (slab_bricks_override > 0) ? slab_bricks_override : max(1, cld(INPLACE_SLAB_MIN_BLOCKS, Int(nblocks[1])*Int(nblocks[2])))
    return max(1, min(sb, nbz))
end

inplace_nb_slabs(ranges, slab_bricks::Int, loopsize::Int) = cld(cld(length(ranges[3]), loopsize), slab_bricks)

# Ranges and number of thread blocks of slab `s`.
function inplace_slab(ranges, nblocks, s::Int, slab_bricks::Int, loopsize::Int)
    rz    = ranges[3]
    first = (s - 1)*slab_bricks*loopsize + 1
    last  = min(s*slab_bricks*loopsize, length(rz))
    return (ranges[1], ranges[2], rz[first:last]), (Int(nblocks[1]), Int(nblocks[2]), cld(last - first + 1, loopsize))
end

# Parts of a commit, as tuples (bricks in z to skip, number of bricks in z, first and last brick-local edge point index, first and last index of a range to skip in the top bricks of the launch): `:all`, `:keep_top` (all but the top z-edge planes of the top bricks, which are read by the next slab) and `:top` (only these planes). The top z-edge planes are contiguous in the brick-local enumeration (see inplace_buffer_index).
function inplace_commit_parts(part::Symbol, bdims::NTuple{3,Int}, e::NTuple{6,Int}, nbz::Int)
    bx, by, bz = bdims
    xlo, xhi, ylo, yhi, zlo, zhi = inplace_clamped_edges(bx, by, bz, e)
    nbe = inplace_nb_edgepoints(bx, by, bz, e)
    if     part === :all      return ((0, nbz, 1, nbe, 1, 0),)
    elseif part === :top      return ((nbz - 1, 1, zlo*bx*by + 1, (zlo + zhi)*bx*by, 1, 0),)
    elseif part === :keep_top return ((0, nbz, 1, nbe, zlo*bx*by + 1, (zlo + zhi)*bx*by),)
    else   @ArgumentError("in-place updates: invalid commit part $part.")
    end
end

# Number of edge points of a brick in a commit part, and the `idx`-th of them (0-based; `apply_skip`: the brick is a top brick of the launch).
@inline inplace_commit_count(li_first::Int, li_last::Int, skip_first::Int, skip_last::Int, apply_skip::Bool) = (li_last - li_first + 1) - (apply_skip ? max(skip_last - skip_first + 1, 0) : 0)
@inline function inplace_commit_li(idx::Int, li_first::Int, skip_first::Int, skip_last::Int, apply_skip::Bool)
    li = li_first + idx
    return (apply_skip && (li >= skip_first)) ? li + max(skip_last - skip_first + 1, 0) : li
end

"""
    free_inplace_buffers!()

Release the side buffers cached for in-place updates (keyword argument `inplace` of memory-optimized kernels); they are reallocated when needed.
"""
function free_inplace_buffers!()
    lock(INPLACE_BUFFER_LOCK) do
        empty!(INPLACE_BUFFER_CACHE)
    end
    return nothing
end

function inplace_commit!(::Val{package}, arrays::Tuple, bufs::Tuple, ranges, ::Val{write_offsets}, ::Val{edges}, ::Val{loopsize}, ::Val{layout}, nblocks, nthreads, stream, part::Symbol=:all) where {package, write_offsets, edges, loopsize, layout}
    bdims = (Int(nthreads[1]), Int(nthreads[2]), Int(loopsize))
    nbs   = (Int(nblocks[1]), Int(nblocks[2]), Int(nblocks[3]))
    for k in 1:length(arrays)
        for (blkz_skip, nbz_launch, li_first, li_last, skip_first, skip_last) in inplace_commit_parts(part, bdims, edges[k], nbs[3])
            if (nbz_launch > 0) && (li_first <= li_last)
                inplace_commit_backend!(Val(package), arrays[k], bufs[k], ranges, write_offsets[k], Val(edges[k]), Val(bdims), nbs, Val(layout), stream, blkz_skip, nbz_launch, li_first, li_last, skip_first, skip_last)
            end
        end
    end
    return nothing
end

function check_no_inplace_hide_communication(metadata::Module)
    if has_inplace(metadata) @IncoherentCallError("@hide_communication: kernels with in-place arrays (keyword argument `inplace` with stencil accesses) cannot be used within @hide_communication, as the computations of the boundary regions and of the inner region run concurrently.") end
    return nothing
end

function check_no_inplace_ad(metadata::Module)
    if has_inplace(metadata) @ArgumentError("automatic differentiation (∇) is not supported for kernels with in-place arrays (keyword argument `inplace`).") end
    return nothing
end
