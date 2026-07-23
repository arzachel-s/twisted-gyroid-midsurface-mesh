# ============================================================
# TWISTED_MESH0.135 - TWISTED GYROID CYLINDER MIDSURFACE
# Python VSCode
# ============================================================

import os
from collections import defaultdict

import numpy as np
from skimage import measure
import trimesh
import pymeshlab as pml


# ============================================================
# FUNCTION: LS-DYNA SHELL QUALITY REPORT
# ============================================================

def ls_dyna_shell_quality_report(mesh, label="FINAL LS-DYNA SHELL QUALITY"):
    vertices = mesh.vertices
    faces = mesh.faces
    tri = vertices[faces]

    e1 = np.linalg.norm(tri[:, 1] - tri[:, 0], axis=1)
    e2 = np.linalg.norm(tri[:, 2] - tri[:, 1], axis=1)
    e3 = np.linalg.norm(tri[:, 0] - tri[:, 2], axis=1)

    longest_edge = np.maximum(np.maximum(e1, e2), e3)
    shortest_edge = np.minimum(np.minimum(e1, e2), e3)
    all_edges = np.hstack([e1, e2, e3])

    area = 0.5 * np.linalg.norm(
        np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]),
        axis=1
    )

    q = area / np.maximum(longest_edge**2, 1.0e-20)
    aspect = longest_edge / np.maximum(shortest_edge, 1.0e-20)

    bad_010 = np.where(q < 0.10)[0]
    bad_005 = np.where(q < 0.05)[0]
    bad_001 = np.where(q < 0.01)[0]
    tiny_edge = np.where(shortest_edge < 0.04)[0]

    print("\n========== {} ==========".format(label))
    print("Elements / triangles         :", len(faces))
    print("Median edge                  : {:.6f} mm".format(np.median(all_edges)))
    print("Mean edge                    : {:.6f} mm".format(np.mean(all_edges)))
    print("Minimum edge                 : {:.6f} mm".format(np.min(all_edges)))
    print("Maximum edge                 : {:.6f} mm".format(np.max(all_edges)))
    print("Minimum quality A/Lmax^2     : {:.6f}".format(np.min(q)))
    print("Median quality A/Lmax^2      : {:.6f}".format(np.median(q)))
    print("Quality < 0.10              :", len(bad_010))
    print("Quality < 0.05              :", len(bad_005))
    print("Quality < 0.01              :", len(bad_001))
    print("Elements with edge < 0.04 mm :", len(tiny_edge))
    print("Maximum aspect ratio         : {:.3f}".format(np.max(aspect)))
    print("Median aspect ratio          : {:.3f}".format(np.median(aspect)))
    print("====================================")

    return q, aspect, tiny_edge


# ============================================================
# PARAMETER GEOMETRI
# ============================================================

R = 6.0
D = 2.0 * R
H = 12.0

cell_size = 6.0
C = 0.0

# Gy biasa = 0.0
# TwGy paper = +10.0 deg/mm
# +10.0 = CCW dari bawah ke atas, dilihat dari +Z
# -10.0 = CW dari bawah ke atas, arah kebalikan
twist_rate_deg_per_mm = 15.0

# ============================================================
# PARAMETER MESH
# ============================================================

grid_spacing = 0.025
target_edge_length = 0.2

remesh_iterations = 30
boundary_smooth_iterations = 4
boundary_smooth_strength = 0.18

min_allowed_edge_length = 0.04
min_allowed_quality = 0.05
max_allowed_aspect_ratio = 10.0

do_remesh = True

# ============================================================
# OUTPUT FILE SETTINGS
# ============================================================

mesh_label = "{:.3f}".format(target_edge_length).rstrip("0").rstrip(".")
twist_label = (
    "untwisted"
    if abs(twist_rate_deg_per_mm) < 1.0e-12
    else "twisted{:g}deg".format(twist_rate_deg_per_mm)
)

twist_folder = "{:g}deg".format(twist_rate_deg_per_mm)

base_save_folder = r"C:\Users\HP\Downloads\TUGAS AKHIR!!!!!!!!!\TA 2 MODEL\twisted code model"
save_folder = os.path.join(base_save_folder, twist_folder)

file_name = "{}_mesh{}.stl".format(twist_label, mesh_label)

os.makedirs(save_folder, exist_ok=True)

file_path = os.path.join(save_folder, file_name)

# ============================================================
# FUNGSI GYROID
# ============================================================

def gyroid_phase(Xp, Yp, Zp):
    return (
        np.sin(Xp) * np.cos(Yp)
        + np.sin(Yp) * np.cos(Zp)
        + np.sin(Zp) * np.cos(Xp)
    )


# ============================================================
# CLEANUP TRIMESH
# ============================================================

def clean_trimesh(mesh):
    """
    Compatible dengan trimesh 4.11.5.
    Fungsi lama remove_duplicate_faces/remove_degenerate_faces
    sudah diganti dengan update_faces(unique_faces/nondegenerate_faces).
    """

    if hasattr(mesh, "unique_faces"):
        mesh.update_faces(mesh.unique_faces())

    if hasattr(mesh, "nondegenerate_faces"):
        mesh.update_faces(mesh.nondegenerate_faces())

    mesh.remove_unreferenced_vertices()

    try:
        trimesh.repair.fix_normals(mesh, multibody=True)
    except TypeError:
        trimesh.repair.fix_normals(mesh)

    return mesh

def snap_top_bottom_boundary(mesh, H, tol=0.08):
    """
    Mengunci vertex boundary yang dekat z=0 dan z=H
    agar rim atas/bawah rata dan tidak bergerigi.
    """

    verts = mesh.vertices.copy()
    faces = mesh.faces.copy()

    boundary_vertices, _ = find_boundary_vertices_and_neighbors(faces)

    z = verts[boundary_vertices, 2]

    bottom_ids = boundary_vertices[np.abs(z - 0.0) < tol]
    top_ids = boundary_vertices[np.abs(z - H) < tol]

    verts[bottom_ids, 2] = 0.0
    verts[top_ids, 2] = H

    print("Snap bottom boundary vertices:", len(bottom_ids))
    print("Snap top boundary vertices   :", len(top_ids))

    mesh_snapped = trimesh.Trimesh(
        vertices=verts,
        faces=faces,
        process=False
    )

    mesh_snapped = clean_trimesh(mesh_snapped)
    return mesh_snapped

def hard_clip_mesh_by_vertices(mesh, R, H, tol=1.0e-6):
    """
    Menghapus face jika ada salah satu vertex yang keluar dari domain:
    r <= R dan 0 <= z <= H.
    Lebih ketat daripada clipping centroid.
    """

    verts = mesh.vertices
    faces = mesh.faces

    fv = verts[faces]

    r = np.sqrt(fv[:, :, 0]**2 + fv[:, :, 1]**2)
    z = fv[:, :, 2]

    keep_faces = (
        np.all(r <= R + tol, axis=1)
        & np.all(z >= 0.0 - tol, axis=1)
        & np.all(z <= H + tol, axis=1)
    )

    print("Hard clip removed faces:", np.sum(~keep_faces))

    mesh.update_faces(keep_faces)
    mesh.remove_unreferenced_vertices()
    mesh = clean_trimesh(mesh)

    return mesh

def project_vertices_to_domain(mesh, R, H, tol=1.0e-9):
    """
    Menjaga vertex tetap di dalam domain silinder setelah remesh/decimate.
    Ini mengurangi vertex kecil yang menonjol keluar radius atau tinggi model.
    """

    verts = mesh.vertices.copy()
    faces = mesh.faces.copy()

    r = np.sqrt(verts[:, 0]**2 + verts[:, 1]**2)
    outside = r > R

    valid = outside & (r > tol)
    verts[valid, 0] = R * verts[valid, 0] / r[valid]
    verts[valid, 1] = R * verts[valid, 1] / r[valid]

    verts[:, 2] = np.clip(verts[:, 2], 0.0, H)

    mesh_projected = trimesh.Trimesh(
        vertices=verts,
        faces=faces,
        process=False
    )

    mesh_projected = clean_trimesh(mesh_projected)
    return mesh_projected

def triangle_quality_metrics(mesh):
    vertices = mesh.vertices
    faces = mesh.faces
    tri = vertices[faces]

    e1 = np.linalg.norm(tri[:, 1] - tri[:, 0], axis=1)
    e2 = np.linalg.norm(tri[:, 2] - tri[:, 1], axis=1)
    e3 = np.linalg.norm(tri[:, 0] - tri[:, 2], axis=1)

    shortest_edge = np.minimum(np.minimum(e1, e2), e3)
    longest_edge = np.maximum(np.maximum(e1, e2), e3)

    area = 0.5 * np.linalg.norm(
        np.cross(
            tri[:, 1] - tri[:, 0],
            tri[:, 2] - tri[:, 0]
        ),
        axis=1
    )

    quality = area / np.maximum(longest_edge**2, 1.0e-20)
    aspect = longest_edge / np.maximum(shortest_edge, 1.0e-20)

    return shortest_edge, longest_edge, quality, aspect

def edge_topology_counts(faces):
    edge_count = defaultdict(int)

    for f in faces:
        edges = [
            tuple(sorted((f[0], f[1]))),
            tuple(sorted((f[1], f[2]))),
            tuple(sorted((f[2], f[0]))),
        ]
        for e in edges:
            edge_count[e] += 1

    boundary_edges_per_face = np.zeros(len(faces), dtype=np.int64)
    nonmanifold_faces = np.zeros(len(faces), dtype=bool)

    for i, f in enumerate(faces):
        edges = [
            tuple(sorted((f[0], f[1]))),
            tuple(sorted((f[1], f[2]))),
            tuple(sorted((f[2], f[0]))),
        ]

        counts = np.array([edge_count[e] for e in edges])
        boundary_edges_per_face[i] = np.sum(counts == 1)
        nonmanifold_faces[i] = np.any(counts > 2)

    nonmanifold_edges = sum(1 for c in edge_count.values() if c > 2)
    free_edges = sum(1 for c in edge_count.values() if c == 1)

    return boundary_edges_per_face, nonmanifold_faces, nonmanifold_edges, free_edges

def remove_duplicate_faces_strict(mesh):
    faces = mesh.faces
    sorted_faces = np.sort(faces, axis=1)
    _, unique_idx = np.unique(sorted_faces, axis=0, return_index=True)

    keep_faces = np.zeros(len(faces), dtype=bool)
    keep_faces[unique_idx] = True

    removed = np.sum(~keep_faces)
    if removed > 0:
        print("Removed duplicate elements:", removed)
        mesh.update_faces(keep_faces)
        mesh.remove_unreferenced_vertices()
        mesh = clean_trimesh(mesh)

    return mesh, removed

def final_integrity_report(mesh):
    sorted_faces = np.sort(mesh.faces, axis=1)
    duplicate_elements = len(sorted_faces) - len(np.unique(sorted_faces, axis=0))

    shortest_edge, _, quality, aspect = triangle_quality_metrics(mesh)
    boundary_edges_per_face, _, nonmanifold_edges, free_edges = edge_topology_counts(mesh.faces)

    abnormal_free_edge_flap = (
        (boundary_edges_per_face >= 2)
        & (
            (shortest_edge < 1.5 * min_allowed_edge_length)
            | (quality < 1.25 * min_allowed_quality)
            | (aspect > 0.8 * max_allowed_aspect_ratio)
        )
    )

    print("\n========== FINAL INTEGRITY GATE ==========")
    print("Minimum edge >= {:.3f} mm       : {}".format(
        min_allowed_edge_length,
        np.min(shortest_edge) >= min_allowed_edge_length
    ))
    print("Maximum aspect <= {:.1f}        : {}".format(
        max_allowed_aspect_ratio,
        np.max(aspect) <= max_allowed_aspect_ratio
    ))
    print("Quality < {:.2f}                : {}".format(
        min_allowed_quality,
        np.sum(quality < min_allowed_quality)
    ))
    print("Duplicate elements              :", duplicate_elements)
    print("Non-manifold edges              :", nonmanifold_edges)
    print("Abnormal free-edge flaps        :", np.sum(abnormal_free_edge_flap))
    print("Total free edges                :", free_edges)
    print("==========================================")

def keep_largest_connected_component(mesh):
    """
    Menghapus fragment mesh yang tidak tersambung ke komponen utama.
    Tujuannya mencegah LS-PrePost membaca triangle/fragment kecil sebagai part sendiri.
    """

    faces = mesh.faces
    edge_to_faces = defaultdict(list)

    for fi, f in enumerate(faces):
        edges = [
            tuple(sorted((f[0], f[1]))),
            tuple(sorted((f[1], f[2]))),
            tuple(sorted((f[2], f[0]))),
        ]
        for e in edges:
            edge_to_faces[e].append(fi)

    neighbors = [set() for _ in range(len(faces))]

    for face_ids in edge_to_faces.values():
        if len(face_ids) < 2:
            continue
        for a in face_ids:
            for b in face_ids:
                if a != b:
                    neighbors[a].add(b)

    visited = np.zeros(len(faces), dtype=bool)
    components = []

    for start in range(len(faces)):
        if visited[start]:
            continue

        stack = [start]
        visited[start] = True
        comp = []

        while stack:
            cur = stack.pop()
            comp.append(cur)

            for nb in neighbors[cur]:
                if not visited[nb]:
                    visited[nb] = True
                    stack.append(nb)

        components.append(np.array(comp, dtype=np.int64))

    if len(components) <= 1:
        print("Connected components            : 1")
        return mesh

    comp_sizes = np.array([len(c) for c in components])
    keep_component = components[np.argmax(comp_sizes)]

    keep_faces = np.zeros(len(faces), dtype=bool)
    keep_faces[keep_component] = True

    print("Connected components            :", len(components))
    print("Largest component faces         :", len(keep_component))
    print("Removed disconnected faces      :", np.sum(~keep_faces))

    mesh.update_faces(keep_faces)
    mesh.remove_unreferenced_vertices()
    mesh = clean_trimesh(mesh)
    return mesh

def prune_boundary_flaps(mesh, max_iterations=10):
    """
    Memangkas flap/lidah tipis di open boundary.
    Ini menargetkan spike yang masih tersambung tipis ke struktur utama,
    sehingga tidak terbaca sebagai disconnected component tetapi bisa meledak saat simulasi.
    """

    total_removed = 0

    for it in range(max_iterations):
        shortest_edge, _, quality, aspect = triangle_quality_metrics(mesh)
        boundary_edges_per_face, nonmanifold_faces, _, _ = edge_topology_counts(mesh.faces)

        free_edge_flap = boundary_edges_per_face >= 2
        too_short_for_mesh = shortest_edge < max(min_allowed_edge_length, 0.35 * target_edge_length)
        poor_flap_quality = quality < 0.12
        high_flap_aspect = aspect > 6.0

        remove_faces = (
            nonmanifold_faces
            | (
                free_edge_flap
                & (
                    too_short_for_mesh
                    | poor_flap_quality
                    | high_flap_aspect
                )
            )
        )

        removed = np.sum(remove_faces)
        print("Boundary flap prune iter {} removed faces: {}".format(it + 1, removed))

        if removed == 0:
            break

        total_removed += removed
        mesh.update_faces(~remove_faces)
        mesh.remove_unreferenced_vertices()
        mesh = clean_trimesh(mesh)

    print("Total boundary flap faces removed:", total_removed)
    return mesh

def prune_top_bottom_boundary_flaps(mesh, H, max_iterations=8):
    """
    Memangkas spike/flap yang berada dekat boundary top dan bottom.
    Area ini paling sensitif terhadap contact dengan plate LS-DYNA.
    """

    tol = max(3.0 * grid_spacing, 0.75 * target_edge_length)
    total_removed = 0

    for it in range(max_iterations):
        shortest_edge, _, quality, aspect = triangle_quality_metrics(mesh)
        boundary_edges_per_face, nonmanifold_faces, _, _ = edge_topology_counts(mesh.faces)

        tri = mesh.vertices[mesh.faces]
        z_min = np.min(tri[:, :, 2], axis=1)
        z_max = np.max(tri[:, :, 2], axis=1)

        near_bottom = z_min <= tol
        near_top = z_max >= H - tol
        near_top_bottom = near_bottom | near_top

        free_edge_flap = boundary_edges_per_face >= 2
        too_short = shortest_edge < max(min_allowed_edge_length, 0.25 * target_edge_length)
        poor_quality = quality < 0.14
        high_aspect = aspect > 8.0

        remove_faces = (
            nonmanifold_faces
            | (
                near_top_bottom
                & free_edge_flap
                & (
                    too_short
                    | poor_quality
                    | high_aspect
                )
            )
        )

        removed = np.sum(remove_faces)
        print("Top-bottom flap prune iter {} removed faces: {}".format(it + 1, removed))

        if removed == 0:
            break

        total_removed += removed
        mesh.update_faces(~remove_faces)
        mesh.remove_unreferenced_vertices()
        mesh = clean_trimesh(mesh)

    print("Total top-bottom flap faces removed:", total_removed)
    return mesh

def project_top_bottom_to_planes(mesh, H):
    """
    Menjaga vertex tetap di antara plate dan membuat free-edge top/bottom planar.
    """

    tol = max(3.0 * grid_spacing, 0.75 * target_edge_length)
    verts = mesh.vertices.copy()
    faces = mesh.faces.copy()

    boundary_vertices, _ = find_boundary_vertices_and_neighbors(faces)
    z_boundary = verts[boundary_vertices, 2]

    bottom_ids = boundary_vertices[np.abs(z_boundary - 0.0) <= tol]
    top_ids = boundary_vertices[np.abs(z_boundary - H) <= tol]

    verts[:, 2] = np.clip(verts[:, 2], 0.0, H)
    verts[bottom_ids, 2] = 0.0
    verts[top_ids, 2] = H

    print("Projected bottom boundary vertices:", len(bottom_ids))
    print("Projected top boundary vertices   :", len(top_ids))

    mesh_projected = trimesh.Trimesh(
        vertices=verts,
        faces=faces,
        process=False
    )

    mesh_projected = clean_trimesh(mesh_projected)
    return mesh_projected

def connected_component_count(mesh):
    faces = mesh.faces
    edge_to_faces = defaultdict(list)

    for fi, f in enumerate(faces):
        edges = [
            tuple(sorted((f[0], f[1]))),
            tuple(sorted((f[1], f[2]))),
            tuple(sorted((f[2], f[0]))),
        ]
        for e in edges:
            edge_to_faces[e].append(fi)

    neighbors = [set() for _ in range(len(faces))]
    for face_ids in edge_to_faces.values():
        if len(face_ids) < 2:
            continue
        for a in face_ids:
            for b in face_ids:
                if a != b:
                    neighbors[a].add(b)

    visited = np.zeros(len(faces), dtype=bool)
    components = 0

    for start in range(len(faces)):
        if visited[start]:
            continue

        components += 1
        stack = [start]
        visited[start] = True

        while stack:
            cur = stack.pop()
            for nb in neighbors[cur]:
                if not visited[nb]:
                    visited[nb] = True
                    stack.append(nb)

    return components

def mesh_quality_failures(mesh):
    sorted_faces = np.sort(mesh.faces, axis=1)
    duplicate_elements = len(sorted_faces) - len(np.unique(sorted_faces, axis=0))

    shortest_edge, _, quality, aspect = triangle_quality_metrics(mesh)
    boundary_edges_per_face, _, nonmanifold_edges, _ = edge_topology_counts(mesh.faces)
    components = connected_component_count(mesh)

    degenerate_triangles = np.sum((shortest_edge <= 1.0e-12) | (quality <= 1.0e-12))
    abnormal_free_edge_flaps = np.sum(
        (boundary_edges_per_face >= 2)
        & (
            (shortest_edge < 1.5 * min_allowed_edge_length)
            | (quality < 1.25 * min_allowed_quality)
            | (aspect > 0.8 * max_allowed_aspect_ratio)
        )
    )

    failures = []

    if np.min(shortest_edge) < min_allowed_edge_length:
        failures.append("min edge < {:.3f} mm".format(min_allowed_edge_length))
    if np.max(aspect) > max_allowed_aspect_ratio:
        failures.append("aspect ratio > {:.1f}".format(max_allowed_aspect_ratio))
    if np.sum(quality < min_allowed_quality) > 0:
        failures.append("quality < {:.2f}".format(min_allowed_quality))
    if duplicate_elements > 0:
        failures.append("duplicate elements > 0")
    if degenerate_triangles > 0:
        failures.append("degenerate triangles > 0")
    if nonmanifold_edges > 0:
        failures.append("non-manifold edges > 0")
    if components > 1:
        failures.append("disconnected fragments remain")
    if abnormal_free_edge_flaps > 0:
        failures.append("abnormal free-edge flaps > 0")

    stats = {
        "min_edge": np.min(shortest_edge),
        "max_aspect": np.max(aspect),
        "quality_below_limit": np.sum(quality < min_allowed_quality),
        "duplicate_elements": duplicate_elements,
        "degenerate_triangles": degenerate_triangles,
        "nonmanifold_edges": nonmanifold_edges,
        "components": components,
        "abnormal_free_edge_flaps": abnormal_free_edge_flaps,
    }

    return failures, stats

def validate_mesh_or_raise(mesh):
    failures, _ = mesh_quality_failures(mesh)

    if failures:
        print("\nMESH REJECTED:")
        for failure in failures:
            print("-", failure)
        raise RuntimeError("Final mesh failed LS-DYNA contact-safe quality gate.")

    print("\nMESH ACCEPTED: LS-DYNA contact-safe quality gate passed.")

def polish_remesh_trimesh(mesh, iterations=8, maxsurfdist=None):
    if maxsurfdist is None:
        maxsurfdist = max(0.015, 0.12 * target_edge_length)

    ms = pml.MeshSet()
    ms.add_mesh(
        pml.Mesh(
            vertex_matrix=np.asarray(mesh.vertices, dtype=np.float64),
            face_matrix=np.asarray(mesh.faces, dtype=np.int32)
        ),
        "contact_safe_polish"
    )

    ms.meshing_remove_duplicate_vertices()
    ms.meshing_remove_duplicate_faces()
    ms.meshing_remove_null_faces()
    ms.meshing_remove_unreferenced_vertices()

    ms.meshing_isotropic_explicit_remeshing(
        iterations=iterations,
        adaptive=False,
        targetlen=pml.PureValue(target_edge_length),
        featuredeg=65.0,
        checksurfdist=True,
        maxsurfdist=pml.PureValue(maxsurfdist),
        splitflag=True,
        collapseflag=True,
        swapflag=True,
        smoothflag=True,
        reprojectflag=True
    )

    ms.meshing_remove_t_vertices(
        method="Edge Collapse",
        threshold=25.0,
        repeat=True
    )

    ms.meshing_remove_null_faces()
    ms.meshing_remove_duplicate_faces()
    ms.meshing_remove_unreferenced_vertices()

    final_pml = ms.current_mesh()

    polished = trimesh.Trimesh(
        vertices=final_pml.vertex_matrix(),
        faces=final_pml.face_matrix(),
        process=False
    )

    polished = clean_trimesh(polished)
    return polished

def remove_gate_failing_faces(mesh):
    shortest_edge, _, quality, aspect = triangle_quality_metrics(mesh)
    boundary_edges_per_face, nonmanifold_faces, _, _ = edge_topology_counts(mesh.faces)

    abnormal_free_edge_flap = (
        (boundary_edges_per_face >= 2)
        & (
            (shortest_edge < 1.5 * min_allowed_edge_length)
            | (quality < 1.25 * min_allowed_quality)
            | (aspect > 0.8 * max_allowed_aspect_ratio)
        )
    )

    remove_faces = (
        (shortest_edge < min_allowed_edge_length)
        | (quality < min_allowed_quality)
        | (aspect > max_allowed_aspect_ratio)
        | nonmanifold_faces
        | abnormal_free_edge_flap
    )

    removed = np.sum(remove_faces)
    print("Removed gate-failing faces:", removed)

    if removed == 0:
        return mesh

    mesh.update_faces(~remove_faces)
    mesh.remove_unreferenced_vertices()
    mesh = clean_trimesh(mesh)
    return mesh

def contact_safe_finalize_mesh(mesh, H, max_passes=5):
    """
    Auto-repair final agar user cukup mengganti target_edge_length.
    Export hanya dilanjutkan jika gate akhir accepted.
    """

    working = mesh.copy()

    for repair_pass in range(1, max_passes + 1):
        print("\n========== CONTACT-SAFE FINALIZE PASS {} ==========".format(repair_pass))

        working = clean_trimesh(working)
        working, _ = remove_duplicate_faces_strict(working)
        working = project_top_bottom_to_planes(working, H)
        working = prune_top_bottom_boundary_flaps(working, H)
        working = prune_boundary_flaps(working)

        working = smooth_boundary_vertices(
            working,
            iterations=boundary_smooth_iterations,
            strength=boundary_smooth_strength
        )

        working = project_top_bottom_to_planes(working, H)
        working = polish_remesh_trimesh(
            working,
            iterations=6,
            maxsurfdist=max(0.015, 0.10 * target_edge_length)
        )

        working, _ = remove_duplicate_faces_strict(working)
        working = project_top_bottom_to_planes(working, H)
        working = keep_largest_connected_component(working)
        working = clean_trimesh(working)

        failures, stats = mesh_quality_failures(working)

        print("Gate check min edge      : {:.6f} mm".format(stats["min_edge"]))
        print("Gate check max aspect    : {:.3f}".format(stats["max_aspect"]))
        print("Gate check quality < lim :", stats["quality_below_limit"])
        print("Gate check duplicates    :", stats["duplicate_elements"])
        print("Gate check non-manifold  :", stats["nonmanifold_edges"])
        print("Gate check components    :", stats["components"])
        print("Gate check boundary flaps:", stats["abnormal_free_edge_flaps"])

        if not failures:
            print("Contact-safe finalize accepted on pass", repair_pass)
            return working

        print("Contact-safe finalize still has:")
        for failure in failures:
            print("-", failure)

        if repair_pass >= 2:
            working = remove_gate_failing_faces(working)
            working = project_top_bottom_to_planes(working, H)
            working = keep_largest_connected_component(working)
            working = clean_trimesh(working)

    validate_mesh_or_raise(working)
    return working

# ============================================================
# QUALITY REPORT
# ============================================================

def triangle_quality_report(vertices, faces, label):
    tri = vertices[faces]

    e1 = np.linalg.norm(tri[:, 1] - tri[:, 0], axis=1)
    e2 = np.linalg.norm(tri[:, 2] - tri[:, 1], axis=1)
    e3 = np.linalg.norm(tri[:, 0] - tri[:, 2], axis=1)

    min_edge = np.minimum(np.minimum(e1, e2), e3)
    longest_edge = np.maximum(np.maximum(e1, e2), e3)
    all_edges = np.hstack([e1, e2, e3])

    area = 0.5 * np.linalg.norm(
        np.cross(
            tri[:, 1] - tri[:, 0],
            tri[:, 2] - tri[:, 0]
        ),
        axis=1
    )

    quality = area / np.maximum(longest_edge**2, 1.0e-20)

    print("\n========== {} ==========".format(label))
    print("Triangles              :", len(faces))
    print("Minimum edge           : {:.6f} mm".format(min_edge.min()))
    print("Median edge            : {:.6f} mm".format(np.median(all_edges)))
    print("Maximum edge           : {:.6f} mm".format(longest_edge.max()))
    print("Minimum quality        : {:.6e}".format(quality.min()))
    print("Median quality         : {:.6f}".format(np.median(quality)))
    print("Quality < 0.01         :", np.sum(quality < 0.01))
    print("Quality < 0.001        :", np.sum(quality < 0.001))
    print("====================================")


# ============================================================
# MESH SIZE REPORT
# ============================================================

def mesh_size_report(mesh, label):
    """
    Menghitung ukuran elemen mesh berdasarkan panjang edge triangle.

    Median edge paling cocok dianggap sebagai 'ukuran mesh akhir'
    karena tidak terlalu dipengaruhi edge ekstrem kecil/besar.
    """

    vertices = mesh.vertices
    faces = mesh.faces

    tri = vertices[faces]

    e1 = np.linalg.norm(tri[:, 1] - tri[:, 0], axis=1)
    e2 = np.linalg.norm(tri[:, 2] - tri[:, 1], axis=1)
    e3 = np.linalg.norm(tri[:, 0] - tri[:, 2], axis=1)

    all_edges = np.hstack([e1, e2, e3])

    min_edge = np.min(all_edges)
    median_edge = np.median(all_edges)
    mean_edge = np.mean(all_edges)
    max_edge = np.max(all_edges)

    print("\n========== {} ==========".format(label))
    print("Mesh akhir berukuran sekitar : {:.4f} mm".format(median_edge))
    print("Minimum edge mesh akhir      : {:.4f} mm".format(min_edge))
    print("Rata-rata edge mesh akhir    : {:.4f} mm".format(mean_edge))
    print("Maximum edge mesh akhir      : {:.4f} mm".format(max_edge))
    print("Jumlah elemen akhir          :", len(faces))
    print("====================================")

    return median_edge, mean_edge, min_edge, max_edge


# ============================================================
# BOUNDARY VERTEX SMOOTHING
# ============================================================

def find_boundary_vertices_and_neighbors(faces):
    edge_count = defaultdict(int)

    for f in faces:
        edges = [
            tuple(sorted((f[0], f[1]))),
            tuple(sorted((f[1], f[2]))),
            tuple(sorted((f[2], f[0]))),
        ]
        for e in edges:
            edge_count[e] += 1

    boundary_edges = [e for e, c in edge_count.items() if c == 1]

    boundary_vertices = set()
    boundary_neighbors = defaultdict(set)

    for a, b in boundary_edges:
        boundary_vertices.add(a)
        boundary_vertices.add(b)
        boundary_neighbors[a].add(b)
        boundary_neighbors[b].add(a)

    return np.array(list(boundary_vertices), dtype=np.int64), boundary_neighbors


def smooth_boundary_vertices(mesh, iterations=8, strength=0.25):
    """
    Menghaluskan vertex di open boundary saja.
    Gaya ini mengikuti model code theo.py: boundary dibiarkan
    bergerak natural sepanjang konektivitasnya, tanpa dipaksa ke radius.
    """

    verts = mesh.vertices.copy()
    faces = mesh.faces.copy()

    boundary_vertices, boundary_neighbors = find_boundary_vertices_and_neighbors(faces)

    print("Boundary vertices:", len(boundary_vertices))

    for _ in range(iterations):
        new_verts = verts.copy()

        for vid in boundary_vertices:
            neigh = list(boundary_neighbors[vid])
            if len(neigh) < 2:
                continue

            avg = verts[neigh].mean(axis=0)
            new_verts[vid] = (1.0 - strength) * verts[vid] + strength * avg

        verts = new_verts

    mesh_smoothed = trimesh.Trimesh(
        vertices=verts,
        faces=faces,
        process=False
    )

    mesh_smoothed = clean_trimesh(mesh_smoothed)
    return mesh_smoothed


# ============================================================
# MAIN
# ============================================================

print("\n======================================================")
print("TWISTED_MESH0.135 - LS-DYNA BALANCED MESH")
print("PYTHON VSCODE VERSION")
print("======================================================")
print("Save folder:", save_folder)
print("File output:", file_path)


# ============================================================
# GRID
# ============================================================

xmin = -R
xmax = R

ymin = -R
ymax = R

zmin = 0.0
zmax = H

x = np.arange(xmin, xmax + grid_spacing, grid_spacing, dtype=np.float32)
y = np.arange(ymin, ymax + grid_spacing, grid_spacing, dtype=np.float32)
z = np.arange(zmin, zmax + grid_spacing, grid_spacing, dtype=np.float32)

print("\nGrid size:", len(x), "x", len(y), "x", len(z))
print("Total voxels:", len(x) * len(y) * len(z))


# ============================================================
# BROADCASTING
# ============================================================

X = x[:, None, None]
Y = y[None, :, None]
Z = z[None, None, :]


# ============================================================
# TWIST TRANSFORM
# ============================================================

twist_rate_rad_per_mm = np.deg2rad(twist_rate_deg_per_mm)

Z_centered = Z - H / 2.0
theta = twist_rate_rad_per_mm * Z_centered

ct = np.cos(theta)
st = np.sin(theta)

X_local = ct * X + st * Y
Y_local = -st * X + ct * Y
Z_local = Z


# ============================================================
# PHASE GYROID
# ============================================================

Xp = 2.0 * np.pi * X_local / cell_size
Yp = 2.0 * np.pi * Y_local / cell_size
Zp = 2.0 * np.pi * Z_local / cell_size


# ============================================================
# FIELD GYROID MIDSURFACE
# ============================================================

print("\nMenghitung implicit field gyroid midsurface...")

F = gyroid_phase(Xp, Yp, Zp).astype(np.float32)


# ============================================================
# MARCHING CUBES
# ============================================================

print("Mengekstrak midsurface F = C...")

verts, faces, normals, values = measure.marching_cubes(
    F,
    level=C,
    spacing=(grid_spacing, grid_spacing, grid_spacing),
    allow_degenerate=False
)

del F

verts[:, 0] += xmin
verts[:, 1] += ymin
verts[:, 2] += zmin

mesh_raw = trimesh.Trimesh(
    vertices=verts,
    faces=faces,
    process=False
)

mesh_raw = clean_trimesh(mesh_raw)

print("\nRaw full-box triangles:", len(mesh_raw.faces))
print("Raw watertight:", mesh_raw.is_watertight)


# ============================================================
# CYLINDER CLIPPING BERDASARKAN CENTROID
# ============================================================

print("\nMemotong ke domain cylinder...")

tri_centroids = mesh_raw.vertices[mesh_raw.faces].mean(axis=1)

r_centroid = np.sqrt(
    tri_centroids[:, 0]**2
    + tri_centroids[:, 1]**2
)

keep_faces = (
    (r_centroid <= R)
    & (tri_centroids[:, 2] >= 0.0)
    & (tri_centroids[:, 2] <= H)
)

mesh_raw.update_faces(keep_faces)
mesh_raw.remove_unreferenced_vertices()
mesh_raw = clean_trimesh(mesh_raw)

print("After clipping triangles:", len(mesh_raw.faces))
print("After clipping watertight:", mesh_raw.is_watertight)

triangle_quality_report(
    mesh_raw.vertices,
    mesh_raw.faces,
    "RAW CLIPPED"
)


# ============================================================
# SMOOTH BOUNDARY SAJA
# ============================================================

print("\nMenghaluskan boundary hasil potongan...")

mesh_raw = smooth_boundary_vertices(
    mesh_raw,
    iterations=boundary_smooth_iterations,
    strength=boundary_smooth_strength
)

triangle_quality_report(
    mesh_raw.vertices,
    mesh_raw.faces,
    "AFTER BOUNDARY SMOOTHING"
)


# ============================================================
# REMESH + DECIMATE
# ============================================================

if do_remesh:
    print("\nMenjalankan isotropic remeshing...")

    ms = pml.MeshSet()

    ms.add_mesh(
        pml.Mesh(
            vertex_matrix=np.asarray(mesh_raw.vertices, dtype=np.float64),
            face_matrix=np.asarray(mesh_raw.faces, dtype=np.int32)
        ),
        "Gy_clean_clipped_raw"
    )

    ms.meshing_remove_duplicate_vertices()
    ms.meshing_remove_duplicate_faces()
    ms.meshing_remove_null_faces()
    ms.meshing_remove_unreferenced_vertices()

    ms.meshing_isotropic_explicit_remeshing(
        iterations=remesh_iterations,
        adaptive=False,
        targetlen=pml.PureValue(target_edge_length),
        featuredeg=45.0,
        checksurfdist=True,
        maxsurfdist=pml.PureValue(0.035),
        splitflag=True,
        collapseflag=True,
        swapflag=True,
        smoothflag=True,
        reprojectflag=True
    )

    ms.meshing_remove_t_vertices(
        method="Edge Collapse",
        threshold=25.0,
        repeat=True
    )

    ms.meshing_remove_null_faces()
    ms.meshing_remove_duplicate_faces()
    ms.meshing_remove_unreferenced_vertices()

    print("\nMenjalankan quality polish remesh untuk mengurangi elemen gepeng...")

    ms.meshing_isotropic_explicit_remeshing(
        iterations=10,
        adaptive=False,
        targetlen=pml.PureValue(target_edge_length),
        featuredeg=65.0,
        checksurfdist=True,
        maxsurfdist=pml.PureValue(0.025),
        splitflag=True,
        collapseflag=True,
        swapflag=True,
        smoothflag=True,
        reprojectflag=True
    )

    ms.meshing_remove_t_vertices(
        method="Edge Collapse",
        threshold=25.0,
        repeat=True
    )

    ms.meshing_remove_null_faces()
    ms.meshing_remove_duplicate_faces()
    ms.meshing_remove_unreferenced_vertices()

    final_pml = ms.current_mesh()

    mesh_final = trimesh.Trimesh(
        vertices=final_pml.vertex_matrix(),
        faces=final_pml.face_matrix(),
        process=False
    )

    mesh_final = clean_trimesh(mesh_final)

else:
    mesh_final = mesh_raw.copy()

mesh_final = contact_safe_finalize_mesh(
    mesh_final,
    H=H,
    max_passes=5
)


# ============================================================
# FINAL FACE COUNT CHECK - TANPA FORCED DECIMATION
# ============================================================

if len(mesh_final.faces) < 90000:
    print("WARNING: Elemen mungkin terlalu sedikit untuk TwGy yang rapi.")
    print("Turunkan target_edge_length ke 0.100 atau 0.095 kalau permukaan masih kasar.")
elif len(mesh_final.faces) > 150000:
    print("WARNING: Elemen cukup banyak. Runtime LS-DYNA bisa berat.")
    print("Kalau terlalu berat, naikkan target_edge_length ke 0.110 atau 0.115.")
else:
    print("Face count masuk akal untuk TwGy shell LS-DYNA.")


# ============================================================
# FINAL CLEANUP + REPORT
# ============================================================

mesh_final = clean_trimesh(mesh_final)

triangle_quality_report(
    mesh_final.vertices,
    mesh_final.faces,
    "FINAL"
)

final_median_edge, final_mean_edge, final_min_edge, final_max_edge = mesh_size_report(
    mesh_final,
    "FINAL MESH SIZE REPORT"
)


# ============================================================
# FINAL CHECK SEBELUM EXPORT
# ============================================================

q_final, aspect_final, tiny_edge_final = ls_dyna_shell_quality_report(
    mesh_final,
    "FINAL LS-DYNA SHELL QUALITY"
)

final_integrity_report(mesh_final)

validate_mesh_or_raise(mesh_final)


# ============================================================
# EXPORT
# ============================================================

mesh_final.export(file_path)


# ============================================================
# SUMMARY
# ============================================================

print("\n✅ File berhasil dibuat:")
print(file_path)

print("\n========== MODEL SUMMARY ==========")
print("Model type              : Twisted Gyroid midsurface clean clipped")
print("Cylinder radius         : {:.3f} mm".format(R))
print("Cylinder diameter       : {:.3f} mm".format(D))
print("Height                  : {:.3f} mm".format(H))
print("Cell size               : {:.3f} mm".format(cell_size))
print("Iso-level C             : {:.3f}".format(C))
print("Twist rate              : {:.3f} deg/mm".format(twist_rate_deg_per_mm))
print("Grid spacing            : {:.3f} mm".format(grid_spacing))
print("Target remesh edge      : {:.3f} mm".format(target_edge_length))
print("Boundary smooth iter    :", boundary_smooth_iterations)
print("Boundary smooth strength:", boundary_smooth_strength)
print("Final triangles         :", len(mesh_final.faces))
print("Mesh akhir berukuran   : {:.4f} mm".format(final_median_edge))
print("Mean mesh edge size    : {:.4f} mm".format(final_mean_edge))
print("Min mesh edge size     : {:.4f} mm".format(final_min_edge))
print("Max mesh edge size     : {:.4f} mm".format(final_max_edge))
print("Watertight              :", mesh_final.is_watertight)
print("Output file             :", file_path)
print("Note                    : Midsurface shell, no physical thickness")
print("===================================")

print("\nSelesai.")
