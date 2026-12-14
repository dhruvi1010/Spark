# assets/

Shared simulation assets used across days.

```
robots/mjcf/   MuJoCo XML robots (e.g. Go2, G1 from MuJoCo Menagerie)
robots/urdf/   URDF robots (ROS, Isaac import)
robots/usd/    USD robots for Isaac Sim / Isaac Lab
scenes/        Shared scenes and terrains
meshes/        STL / OBJ / DAE / GLB meshes
textures/      Images used by scenes
```

## Rules
1. **Small text assets** (XML, URDF, configs) are committed normally.
2. **Binary assets** (meshes, USD, textures) go through Git LFS (see `.gitattributes`). Run `git lfs install` once.
3. **Large third-party assets** (full Menagerie, Isaac asset packs, datasets) are **not** committed. Download them with a script and write the source URL and license in `SOURCES.md` here.
4. Day-specific small files go in `days/dN/assets/`. If two days need the same file, move it here.
5. Datasets and recordings go in `data/` (git-ignored).
