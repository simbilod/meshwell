import tempfile
from pathlib import Path

import numpy as np
import shapely

from meshwell.cad_occ import cad_occ
from meshwell.mesh import mesh
from meshwell.model import ModelManager
from meshwell.occ_xao_writer import write_xao
from meshwell.polysurface import PolySurface


def test_mesh_in_memory():
    """Mesh directly from a transient XAO (no permanent CAD file on disk)."""
    poly = shapely.box(0.0, 0.0, 1.0, 1.0)
    surf = PolySurface(polygons=poly, physical_name="surf")

    with tempfile.TemporaryDirectory() as tmpdir:
        xao = Path(tmpdir) / "cad.xao"
        write_xao(cad_occ([surf]), xao)

        output_msh = Path(tmpdir) / "cad.msh"
        mesh_obj = mesh(
            dim=2,
            input_file=xao,
            output_file=output_msh,
            default_characteristic_length=0.1,
        )
    assert mesh_obj is not None


def test_periodic_box_faces():
    """Opposite faces of a unit cell must share a translated node map."""
    manager = ModelManager(n_threads=1)
    manager.ensure_initialized()
    try:
        model = manager.model
        volume = model.occ.addBox(0, 0, 0, 1, 1, 1)
        manager.sync_model()
        model.addPhysicalGroup(3, [volume], name="box")
        faces = sorted(
            (tag for _, tag in model.getEntities(2)),
            key=lambda tag: model.occ.getCenterOfMass(2, tag)[0],
        )
        left, right = faces[0], faces[-1]
        model.addPhysicalGroup(2, [left], name="left")
        model.addPhysicalGroup(2, [right], name="right")

        mesh(
            dim=3,
            model=manager,
            gmsh_version=2.2,
            default_characteristic_length=0.25,
            periodic_entities=[("right", "left")],
        )

        master, nodes, master_nodes, transform = model.mesh.getPeriodicNodes(2, right)
        assert master == left
        assert len(nodes) == len(master_nodes) > 0
        np.testing.assert_allclose(
            transform.reshape(4, 4)[:3, 3], [1, 0, 0], atol=1e-12
        )
    finally:
        manager.finalize()
