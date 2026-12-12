"""Gmsh mesh generators for the verification ladder and Turek-Hron FSI domain.

All physical dimensions are taken from configs/benchmark/turek_hron.yaml (Turek & Hron 2006;
Schaefer & Turek 1996). For coupled FSI meshes we fragment the fluid and solid surfaces in
Gmsh OpenCASCADE so the fluid-solid interface is strictly node- and facet-conforming.
"""

from __future__ import annotations

from dataclasses import dataclass

import gmsh
import numpy as np
from dolfinx import io, mesh
from mpi4py import MPI

# Cell tags (dim = 2)
CELL_FLUID = 1
CELL_SOLID = 2

# Facet tags (dim = 1)
TAG_INLET = 1
TAG_OUTLET = 2
TAG_WALLS = 3
TAG_CYLINDER = 4
TAG_INTERFACE = 5
TAG_CLAMP = 6


@dataclass
class DomainMesh:
    domain: mesh.Mesh
    cell_tags: mesh.MeshTags | None
    facet_tags: mesh.MeshTags


@dataclass
class CoupledMeshes:
    """Conforming fluid and solid submeshes extracted from one unified Gmsh mesh."""

    parent: DomainMesh
    fluid: DomainMesh
    solid: DomainMesh
    fluid_vertex_to_parent: np.ndarray
    solid_vertex_to_parent: np.ndarray


def _transfer_facet_tags(
    parent_mesh: mesh.Mesh,
    parent_ft: mesh.MeshTags,
    sub_mesh: mesh.Mesh,
    cell_map,
    vertex_map,
) -> mesh.MeshTags:
    """Map parent facet tags onto a codimension-0 submesh via vertex-pair matching."""
    tdim = parent_mesh.topology.dim
    fdim = tdim - 1
    parent_mesh.topology.create_connectivity(fdim, 0)
    sub_mesh.topology.create_connectivity(fdim, 0)
    sub_mesh.topology.create_connectivity(fdim, tdim)

    p_f2v = parent_mesh.topology.connectivity(fdim, 0)
    s_f2v = sub_mesh.topology.connectivity(fdim, 0)

    # Map submesh local vertex -> parent local vertex
    # In dolfinx 0.11, EntityMap.sub_topology_to_topology maps sub indices -> parent indices
    num_sub_verts = sub_mesh.topology.index_map(0).size_local
    sub_to_parent_v = vertex_map.sub_topology_to_topology(
        np.arange(num_sub_verts, dtype=np.int32), inverse=False
    )

    # Build lookup from sorted parent vertex pair -> facet tag value
    p_tag_lookup: dict[tuple[int, int], int] = {}
    for f_idx, val in zip(parent_ft.indices, parent_ft.values, strict=True):
        vs = p_f2v.links(int(f_idx))
        key = (int(min(vs[0], vs[1])), int(max(vs[0], vs[1])))
        p_tag_lookup[key] = int(val)

    num_sub_facets = sub_mesh.topology.index_map(fdim).size_local
    indices = []
    values = []
    for sf in range(num_sub_facets):
        svs = s_f2v.links(sf)
        pv0, pv1 = int(sub_to_parent_v[svs[0]]), int(sub_to_parent_v[svs[1]])
        key = (min(pv0, pv1), max(pv0, pv1))
        if key in p_tag_lookup:
            indices.append(sf)
            values.append(p_tag_lookup[key])

    indices_arr = np.array(indices, dtype=np.int32)
    values_arr = np.array(values, dtype=np.int32)
    order = np.argsort(indices_arr)
    return mesh.meshtags(sub_mesh, fdim, indices_arr[order], values_arr[order])


def build_rigid_cylinder_mesh(
    L: float = 2.2,
    H: float = 0.41,
    cx: float = 0.2,
    cy: float = 0.2,
    r: float = 0.05,
    h_cyl: float = 0.01,
    h_far: float = 0.05,
    comm: MPI.Comm = MPI.COMM_WORLD,
) -> DomainMesh:
    """2D channel with a rigid circular cylinder (Schaefer & Turek 1996 DFG 2D-1/2/3)."""
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("dfg_cylinder")
    try:
        rect = gmsh.model.occ.addRectangle(0.0, 0.0, 0.0, L, H)
        cyl = gmsh.model.occ.addDisk(cx, cy, 0.0, r, r)
        fluid_dimtags, _ = gmsh.model.occ.cut([(2, rect)], [(2, cyl)])
        gmsh.model.occ.synchronize()

        fluid_surf = fluid_dimtags[0][1]
        gmsh.model.addPhysicalGroup(2, [fluid_surf], CELL_FLUID)

        inlet, outlet, walls, cylinder = [], [], [], []
        for _, curve in gmsh.model.getEntities(dim=1):
            x, y, _ = gmsh.model.occ.getCenterOfMass(1, curve)
            if np.isclose(x, 0.0, atol=1e-6):
                inlet.append(curve)
            elif np.isclose(x, L, atol=1e-6):
                outlet.append(curve)
            elif np.isclose(y, 0.0, atol=1e-6) or np.isclose(y, H, atol=1e-6):
                walls.append(curve)
            else:
                cylinder.append(curve)

        gmsh.model.addPhysicalGroup(1, inlet, TAG_INLET)
        gmsh.model.addPhysicalGroup(1, outlet, TAG_OUTLET)
        gmsh.model.addPhysicalGroup(1, walls, TAG_WALLS)
        gmsh.model.addPhysicalGroup(1, cylinder, TAG_CYLINDER)

        # Graded size field: fine near cylinder & wake, coarser downstream
        f_dist = gmsh.model.mesh.field.add("Distance")
        gmsh.model.mesh.field.setNumbers(f_dist, "CurvesList", cylinder)
        gmsh.model.mesh.field.setNumber(f_dist, "Sampling", 100)
        f_th = gmsh.model.mesh.field.add("Threshold")
        gmsh.model.mesh.field.setNumber(f_th, "InField", f_dist)
        gmsh.model.mesh.field.setNumber(f_th, "SizeMin", h_cyl)
        gmsh.model.mesh.field.setNumber(f_th, "SizeMax", h_far)
        gmsh.model.mesh.field.setNumber(f_th, "DistMin", 0.04)
        gmsh.model.mesh.field.setNumber(f_th, "DistMax", 0.35)

        # Wake box refinement behind cylinder
        f_box = gmsh.model.mesh.field.add("Box")
        gmsh.model.mesh.field.setNumber(f_box, "VIn", 1.8 * h_cyl)
        gmsh.model.mesh.field.setNumber(f_box, "VOut", h_far)
        gmsh.model.mesh.field.setNumber(f_box, "XMin", cx - 0.08)
        gmsh.model.mesh.field.setNumber(f_box, "XMax", 1.1)
        gmsh.model.mesh.field.setNumber(f_box, "YMin", 0.06)
        gmsh.model.mesh.field.setNumber(f_box, "YMax", 0.35)
        gmsh.model.mesh.field.setNumber(f_box, "Thickness", 0.15)

        f_min = gmsh.model.mesh.field.add("Min")
        gmsh.model.mesh.field.setNumbers(f_min, "FieldsList", [f_th, f_box])
        gmsh.model.mesh.field.setAsBackgroundMesh(f_min)

        gmsh.option.setNumber("Mesh.Algorithm", 6)  # Frontal-Delaunay
        gmsh.model.mesh.generate(2)
        mdata = io.gmsh.model_to_mesh(gmsh.model, comm, 0, gdim=2)
    finally:
        gmsh.finalize()

    assert mdata.facet_tags is not None
    return DomainMesh(domain=mdata.mesh, cell_tags=mdata.cell_tags, facet_tags=mdata.facet_tags)


def build_turek_hron_meshes(
    L: float = 2.5,
    H: float = 0.41,
    cx: float = 0.2,
    cy: float = 0.2,
    r: float = 0.05,
    flag_tip_x: float = 0.6,
    flag_h: float = 0.02,
    h_flag: float = 0.008,
    h_cyl: float = 0.012,
    h_far: float = 0.055,
    comm: MPI.Comm = MPI.COMM_WORLD,
) -> CoupledMeshes:
    """Conforming fluid + solid meshes for Turek & Hron (2006) CFD/CSM/FSI benchmarks.

    The flag is [cx, flag_tip_x] x [cy - flag_h/2, cy + flag_h/2] minus the cylinder disk,
    so its left end attaches cleanly along the circular arc at x ~ 0.24899 and its right
    bottom corner is at (0.6, 0.19), matching Turek & Hron (2006) Sec. 2.4.
    """
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("turek_hron")
    try:
        rect = gmsh.model.occ.addRectangle(0.0, 0.0, 0.0, L, H)
        cyl = gmsh.model.occ.addDisk(cx, cy, 0.0, r, r)
        # Flag overlaps the cylinder slightly on the left; cutting cyl gives exact arc clamp
        flag_raw = gmsh.model.occ.addRectangle(cx, cy - 0.5 * flag_h, 0.0, flag_tip_x - cx, flag_h)

        # Cut cylinder from both rectangle and flag
        flag_cut, _ = gmsh.model.occ.cut([(2, flag_raw)], [(2, cyl)], removeTool=False)
        chan_cut, _ = gmsh.model.occ.cut([(2, rect)], [(2, cyl)], removeTool=True)
        # Fragment channel with flag -> two conforming surfaces sharing the FSI interface
        frags, _ = gmsh.model.occ.fragment(chan_cut, flag_cut)
        gmsh.model.occ.synchronize()

        # Identify solid (smaller area) vs fluid (larger area)
        surf_areas = [(gmsh.model.occ.getMass(2, s), s) for _, s in frags]
        surf_areas.sort()
        solid_surf = surf_areas[0][1]
        fluid_surf = surf_areas[1][1]

        gmsh.model.addPhysicalGroup(2, [fluid_surf], CELL_FLUID)
        gmsh.model.addPhysicalGroup(2, [solid_surf], CELL_SOLID)

        # Classify 1D curves by adjacency to fluid_surf and solid_surf
        fluid_bdy = {abs(t) for _, t in gmsh.model.getBoundary([(2, fluid_surf)], oriented=False)}
        solid_bdy = {abs(t) for _, t in gmsh.model.getBoundary([(2, solid_surf)], oriented=False)}

        interface = sorted(fluid_bdy & solid_bdy)
        clamp = sorted(solid_bdy - fluid_bdy)

        inlet, outlet, walls, cylinder = [], [], [], []
        for curve in sorted(fluid_bdy - solid_bdy):
            x, y, _ = gmsh.model.occ.getCenterOfMass(1, curve)
            if np.isclose(x, 0.0, atol=1e-6):
                inlet.append(curve)
            elif np.isclose(x, L, atol=1e-6):
                outlet.append(curve)
            elif np.isclose(y, 0.0, atol=1e-6) or np.isclose(y, H, atol=1e-6):
                walls.append(curve)
            else:
                cylinder.append(curve)

        gmsh.model.addPhysicalGroup(1, inlet, TAG_INLET)
        gmsh.model.addPhysicalGroup(1, outlet, TAG_OUTLET)
        gmsh.model.addPhysicalGroup(1, walls, TAG_WALLS)
        gmsh.model.addPhysicalGroup(1, cylinder, TAG_CYLINDER)
        gmsh.model.addPhysicalGroup(1, interface, TAG_INTERFACE)
        gmsh.model.addPhysicalGroup(1, clamp, TAG_CLAMP)

        # Graded size field: fine around flag & interface, medium around cylinder & wake
        f_flag_d = gmsh.model.mesh.field.add("Distance")
        gmsh.model.mesh.field.setNumbers(f_flag_d, "CurvesList", interface + clamp)
        gmsh.model.mesh.field.setNumber(f_flag_d, "Sampling", 150)
        f_flag_th = gmsh.model.mesh.field.add("Threshold")
        gmsh.model.mesh.field.setNumber(f_flag_th, "InField", f_flag_d)
        gmsh.model.mesh.field.setNumber(f_flag_th, "SizeMin", h_flag)
        gmsh.model.mesh.field.setNumber(f_flag_th, "SizeMax", h_far)
        gmsh.model.mesh.field.setNumber(f_flag_th, "DistMin", 0.03)
        gmsh.model.mesh.field.setNumber(f_flag_th, "DistMax", 0.25)

        f_cyl_d = gmsh.model.mesh.field.add("Distance")
        gmsh.model.mesh.field.setNumbers(f_cyl_d, "CurvesList", cylinder)
        gmsh.model.mesh.field.setNumber(f_cyl_d, "Sampling", 100)
        f_cyl_th = gmsh.model.mesh.field.add("Threshold")
        gmsh.model.mesh.field.setNumber(f_cyl_th, "InField", f_cyl_d)
        gmsh.model.mesh.field.setNumber(f_cyl_th, "SizeMin", h_cyl)
        gmsh.model.mesh.field.setNumber(f_cyl_th, "SizeMax", h_far)
        gmsh.model.mesh.field.setNumber(f_cyl_th, "DistMin", 0.03)
        gmsh.model.mesh.field.setNumber(f_cyl_th, "DistMax", 0.30)

        # Sweep region around flapping flag
        f_box = gmsh.model.mesh.field.add("Box")
        gmsh.model.mesh.field.setNumber(f_box, "VIn", 1.8 * h_cyl)
        gmsh.model.mesh.field.setNumber(f_box, "VOut", h_far)
        gmsh.model.mesh.field.setNumber(f_box, "XMin", 0.12)
        gmsh.model.mesh.field.setNumber(f_box, "XMax", 1.15)
        gmsh.model.mesh.field.setNumber(f_box, "YMin", 0.05)
        gmsh.model.mesh.field.setNumber(f_box, "YMax", 0.36)
        gmsh.model.mesh.field.setNumber(f_box, "Thickness", 0.15)

        f_min = gmsh.model.mesh.field.add("Min")
        gmsh.model.mesh.field.setNumbers(f_min, "FieldsList", [f_flag_th, f_cyl_th, f_box])
        gmsh.model.mesh.field.setAsBackgroundMesh(f_min)

        gmsh.option.setNumber("Mesh.Algorithm", 6)
        gmsh.model.mesh.generate(2)
        mdata = io.gmsh.model_to_mesh(gmsh.model, comm, 0, gdim=2)
    finally:
        gmsh.finalize()

    parent_mesh = mdata.mesh
    assert mdata.cell_tags is not None and mdata.facet_tags is not None
    parent_mesh.topology.create_connectivity(1, 2)
    parent_mesh.topology.create_connectivity(2, 0)

    fluid_cells = mdata.cell_tags.find(CELL_FLUID)
    solid_cells = mdata.cell_tags.find(CELL_SOLID)

    f_mesh, f_cmap, f_vmap, _ = mesh.create_submesh(parent_mesh, 2, fluid_cells)
    s_mesh, s_cmap, s_vmap, _ = mesh.create_submesh(parent_mesh, 2, solid_cells)

    f_ft = _transfer_facet_tags(parent_mesh, mdata.facet_tags, f_mesh, f_cmap, f_vmap)
    s_ft = _transfer_facet_tags(parent_mesh, mdata.facet_tags, s_mesh, s_cmap, s_vmap)

    nf_v = f_mesh.topology.index_map(0).size_local
    ns_v = s_mesh.topology.index_map(0).size_local
    f_v2p = f_vmap.sub_topology_to_topology(np.arange(nf_v, dtype=np.int32), inverse=False)
    s_v2p = s_vmap.sub_topology_to_topology(np.arange(ns_v, dtype=np.int32), inverse=False)

    return CoupledMeshes(
        parent=DomainMesh(parent_mesh, mdata.cell_tags, mdata.facet_tags),
        fluid=DomainMesh(f_mesh, None, f_ft),
        solid=DomainMesh(s_mesh, None, s_ft),
        fluid_vertex_to_parent=f_v2p,
        solid_vertex_to_parent=s_v2p,
    )
