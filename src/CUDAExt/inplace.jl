## COMMIT KERNEL FOR IN-PLACE UPDATES (copy of the deferred edge points from the side buffer into the array; see src/inplace.jl)

# One thread block per brick of the memory-optimized kernel; the threads iterate over the edge points of the brick.
function inplace_commit_kernel_cuda!(A, buf, ranges, w, ::Val{e}, ::Val{bdims}, nblocks_xy, layout::Val) where {e, bdims}
    blkx, blky, blkz = Int(CUDA.blockIdx().x), Int(CUDA.blockIdx().y), Int(CUDA.blockIdx().z)
    nbe = ParallelStencil.inplace_nb_edgepoints(bdims[1], bdims[2], bdims[3], e)
    li  = Int(CUDA.threadIdx().x)
    while li <= nbe
        ParallelStencil.inplace_commit_entry!(A, buf, ranges, w, e, bdims, nblocks_xy, layout, li, blkx, blky, blkz)
        li += Int(CUDA.blockDim().x)
    end
    return nothing
end

function ParallelStencil.inplace_commit_backend!(::Val{:CUDA}, A, buf, ranges, w, e::Val, bdims::Val, nblocks, layout::Val, stream)
    CUDA.@cuda blocks=nblocks threads=256 stream=stream inplace_commit_kernel_cuda!(A, buf, ranges, w, e, bdims, (nblocks[1], nblocks[2]), layout)
    return nothing
end
