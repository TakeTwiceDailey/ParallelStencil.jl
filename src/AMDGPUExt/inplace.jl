## COMMIT KERNEL FOR IN-PLACE UPDATES (copy of the deferred edge points from the side buffer into the array; see src/inplace.jl)

# One workgroup per brick of the memory-optimized kernel; the workitems iterate over the edge points of the brick.
function inplace_commit_kernel_amdgpu!(A, buf, ranges, w, ::Val{e}, ::Val{bdims}, nblocks_xy, layout::Val) where {e, bdims}
    blkx, blky, blkz = Int(AMDGPU.workgroupIdx().x), Int(AMDGPU.workgroupIdx().y), Int(AMDGPU.workgroupIdx().z)
    nbe = ParallelStencil.inplace_nb_edgepoints(bdims[1], bdims[2], bdims[3], e)
    li  = Int(AMDGPU.workitemIdx().x)
    while li <= nbe
        ParallelStencil.inplace_commit_entry!(A, buf, ranges, w, e, bdims, nblocks_xy, layout, li, blkx, blky, blkz)
        li += Int(AMDGPU.workgroupDim().x)
    end
    return nothing
end

function ParallelStencil.inplace_commit_backend!(::Val{:AMDGPU}, A, buf, ranges, w, e::Val, bdims::Val, nblocks, layout::Val, stream)
    AMDGPU.@roc gridsize=nblocks groupsize=256 stream=stream inplace_commit_kernel_amdgpu!(A, buf, ranges, w, e, bdims, (nblocks[1], nblocks[2]), layout)
    return nothing
end
