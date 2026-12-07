import numpy as np

from bladetwin import fea


def test_tet10_reorder_swaps_last_two_midside_nodes():
    conn = np.arange(1, 11).reshape(1, 10)
    out = fea.gmsh_tet10_to_calculix(conn)
    assert list(out[0]) == [1, 2, 3, 4, 5, 6, 7, 8, 10, 9]
    assert list(conn[0]) == list(range(1, 11))          # input untouched


def test_deck_for_a_single_tetrahedron(tmp_path):
    verts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
    mids = [(0, 1), (1, 2), (2, 0), (3, 0), (3, 2), (3, 1)]
    coords = np.vstack([verts] + [(verts[i] + verts[j]) / 2 for i, j in mids])
    deck = tmp_path / "t.inp"
    stats = fea.write_calculix_deck(str(deck), np.arange(1, 11), coords, [1],
                                    np.arange(1, 11).reshape(1, 10))
    text = deck.read_text()
    assert stats["elements"] == 1 and stats["root_nodes"] >= 3 and stats["tip_nodes"] == 1
    for needle in ("*NSET, NSET=NALL", "*NSET, NSET=ROOT_FIXED", "*ELEMENT, TYPE=C3D10, ELSET=EALL",
                   "CENTRIF", "*UNCOUPLED TEMPERATURE-DISPLACEMENT, STEADY STATE"):
        assert needle in text
    assert "1, 2, 3, 4, 5, 6, 7, 8, 10, 9" in text      # reordered connectivity


def test_von_mises_known_cases():
    assert abs(fea.von_mises(100, 0, 0, 0, 0, 0) - 100) < 1e-9          # uniaxial
    assert abs(fea.von_mises(0, 0, 0, 50, 0, 0) - 50 * 3 ** 0.5) < 1e-9  # pure shear


def test_dat_parser_ignores_nodal_rows(tmp_path):
    dat = tmp_path / "x.dat"
    dat.write_text(
        " displacements (vx,vy,vz) for set NALL and time  0.1E+01\n"
        "         1  0.0E+00  0.0E+00  0.0E+00  4.0E+02\n"
        " stresses (elem, integ.pnt.,sxx,syy,szz,sxy,sxz,syz) for set EALL and time  0.1E+01\n"
        "         7   1  1.0E+02  0.0E+00  0.0E+00  0.0E+00  0.0E+00  0.0E+00\n"
        "         7   2 -2.0E+02  0.0E+00  0.0E+00  0.0E+00  0.0E+00  0.0E+00\n")
    elems, ips, vm = fea.parse_dat_stresses(str(dat))
    assert list(elems) == [7, 7] and list(ips) == [1, 2]
    assert np.allclose(vm, [100.0, 200.0])
