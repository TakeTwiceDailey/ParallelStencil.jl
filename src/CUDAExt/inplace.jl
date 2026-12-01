## COMMIT KERNEL FOR IN-PLACE UPDATES (copy of the deferred edge points from the side buffer into the array; see src/inplace.jl)

# One thread block per brick of the memory-optimized kernel (the first `blkz_skip` bricks in z are skipped); the threads iterate over the edge points `li_first:li_last` of the brick, except for `skip_first:skip_last` in the top bricks of the launch.
function inplace_commit_kernel_cuda!(A, buf, ranges, w, ::Val{e}, ::Val{bdims}, nblocks_xy, layout::Val, blkz_skip::Int, li_first::Int, li_last::Int, skip_first::Int, skip_last::Int) where {e, bdims}
    blkx, blky, blkz = Int(CUDA.blockIdx().x), Int(CUDA.blockIdx().y), Int(CUDA.blockIdx().z) + blkz_skip
    apply_skip = (Int(CUDA.blockIdx().z) == Int(CUDA.gridDim().z))
    nli = ParallelStencil.inplace_commit_count(li_first, li_last, skip_first, skip_last, apply_skip)
    idx = Int(CUDA.threadIdx().x) - 1
    while idx < nli
        li = ParallelStencil.inplace_commit_li(idx, li_first, skip_first, skip_last, apply_skip)
        ParallelStencil.inplace_commit_entry!(A, buf, ranges, w, e, bdims, nblocks_xy, layout, li, blkx, blky, blkz)
        idx += Int(CUDA.blockDim().x)
    end
    return nothing
end

function ParallelStencil.inplace_commit_backend!(::Val{:CUDA}, A, buf, ranges, w, e::Val, bdims::Val, nblocks, layout::Val, stream, blkz_skip::Int, nbz_launch::Int, li_first::Int, li_last::Int, skip_first::Int, skip_last::Int)
    nthreads = min(256, cld(li_last - li_first + 1, 32)*32)
    CUDA.@cuda blocks=(nblocks[1], nblocks[2], nbz_launch) threads=nthreads stream=stream inplace_commit_kernel_cuda!(A, buf, ranges, w, e, bdims, (nblocks[1], nblocks[2]), layout, blkz_skip, li_first, li_last, skip_first, skip_last)
    return nothing
end
