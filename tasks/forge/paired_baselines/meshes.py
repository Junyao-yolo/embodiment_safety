"""Export Factory visual meshes in the articulation root frame (metres)."""
from pathlib import Path
import numpy as np
from pxr import Usd, UsdGeom

assets=Path(__file__).resolve().parents[3]/"outputs/datasets/forge/paired_render_assets"
for usd in sorted(assets.glob("factory_*.usd")):
    dest=usd.with_suffix(".obj")
    stage=Usd.Stage.Open(str(usd))
    root=stage.GetDefaultPrim()
    xf=UsdGeom.XformCache()
    meshes=[p for p in stage.Traverse() if p.IsA(UsdGeom.Mesh) and "collision" not in str(p.GetPath()).lower()]
    assert meshes, usd
    vertex_offset=1
    tmp=dest.with_suffix(".obj.part")
    with tmp.open("w") as out:
        for prim in meshes:
            mesh=UsdGeom.Mesh(prim)
            points=np.asarray(mesh.GetPointsAttr().Get(),dtype=float)
            frame=np.asarray(xf.ComputeRelativeTransform(prim,root)[0])
            xyz=points@frame[:3,:3]+frame[3,:3]
            np.savetxt(out,xyz,fmt="v %.8f %.8f %.8f")
            counts=np.asarray(mesh.GetFaceVertexCountsAttr().Get())
            faces=np.asarray(mesh.GetFaceVertexIndicesAttr().Get())+vertex_offset
            idx=0
            for size in counts:
                face=faces[idx:idx+size]
                for j in range(1,size-1): out.write(f"f {face[0]} {face[j]} {face[j+1]}\n")
                idx+=size
            vertex_offset+=len(points)
    tmp.replace(dest)
    print(dest.name,vertex_offset-1, flush=True)
