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

function inplace_buffers(arrays::Tuple, ::Val{layout}, ::Val{edges}, ::Val{loopsize}, nblocks, nthreads, stream) where {layout, edges, loopsize}
    return ntuple(k -> inplace_buffer(arrays[k], k, layout, edges[k], loopsize, nblocks, nthreads, stream), length(arrays))
end

function inplace_buffer(A, slot::Int, layout::Symbol, e::NTuple{6,Int}, loopsize::Int, nblocks, nthreads, stream)
    if ndims(A) != 3 @ArgumentError("in-place updates (keyword argument `inplace`): in-place arrays must be three-dimensional (obtained an array with $(ndims(A)) dimensions).") end
    shape = (layout === :compact) ? (inplace_buffer_length(nthreads[1], nthreads[2], loopsize, nblocks[1], nblocks[2], nblocks[3], e),) : size(A)
    key   = (typeof(A), shape, slot, objectid(stream))
    lock(INPLACE_BUFFER_LOCK) do
        get!(() -> similar(A, eltype(A), shape), INPLACE_BUFFER_CACHE, key)
    end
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

function inplace_commit!(::Val{package}, arrays::Tuple, bufs::Tuple, ranges, ::Val{write_offsets}, ::Val{edges}, ::Val{loopsize}, ::Val{layout}, nblocks, nthreads, stream) where {package, write_offsets, edges, loopsize, layout}
    bdims = (Int(nthreads[1]), Int(nthreads[2]), Int(loopsize))
    nbs   = (Int(nblocks[1]), Int(nblocks[2]), Int(nblocks[3]))
    for k in 1:length(arrays)
        inplace_commit_backend!(Val(package), arrays[k], bufs[k], ranges, write_offsets[k], Val(edges[k]), Val(bdims), nbs, Val(layout), stream)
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
