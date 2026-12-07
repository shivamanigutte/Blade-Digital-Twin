.PHONY: install install-full test demo full clean

install:            ## core deps only
	pip install -r requirements-dev.txt && pip install -e .

install-full:       ## everything (TensorFlow, CadQuery, Gmsh, PyVista)
	pip install -r requirements-full.txt -r requirements-dev.txt && pip install -e .

test:
	python -m pytest -q

demo:               ## no TensorFlow/CAD needed
	python main.py --skip-pinn

full:               ## CAD + mesh + deck + PINN + twin
	python main.py --render

clean:
	rm -rf results/* cad/step_files/*.step fea/mesh_files/*.msh fea/calculix/* models/*.h5 .pytest_cache
